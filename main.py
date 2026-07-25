"""Resumable Playwright worker for Syntx.ai Runway image-to-video jobs.

The worker consumes matching image and prompt queues, maintains a dedicated
persistent browser profile, selects the requested generation settings, tracks
the exact response card and provider task, verifies the downloaded MP4, and
checkpoints pending downloads before any browser restart. Re-running the same
queue skips validated videos and recovers known active jobs before submitting
new generations.

Provider selectors live in the local ``config.json`` copied from
``config.example.json``. They are operational compatibility settings and may
need maintenance after a Syntx.ai interface update.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

from pipeline.video_quality import analyze_candidate

BASE_DIR = Path(__file__).resolve().parent


class GenerationRejectedError(RuntimeError):
    """The bot message for the current request explicitly reports failure."""


class GenerationStuckError(RuntimeError):
    """The server created a placeholder but never started or completed its task."""


class BatchIncompleteError(RuntimeError):
    """The current batch must stop without consuming or misclassifying more inputs."""


class DownloadPendingError(RuntimeError):
    """Generation succeeded, but its exact video has not reached disk yet."""


class PreparationFailedError(RuntimeError):
    """The page could not be prepared, so no generation request was submitted."""


class SessionRestartRequiredError(RuntimeError):
    """The browser session must be recreated while filesystem checkpoints remain."""


class StaticVideoError(RuntimeError):
    """The downloaded MP4 is valid but contains no meaningful visible motion."""


@dataclass(frozen=True)
class GenerationResult:
    message_id: str
    video_url: str = ""
    bot_ids_before: tuple[str, ...] = ()


def load_config() -> dict:
    configured_path = os.environ.get("SYNTX_CONFIG_PATH", "").strip()
    cfg_path = Path(configured_path).expanduser() if configured_path else BASE_DIR / "config.json"
    if not cfg_path.is_absolute():
        cfg_path = (BASE_DIR / cfg_path).resolve()
    if not cfg_path.exists():
        print("config.json не найден рядом со скриптом.")
        sys.exit(1)
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_logger(logs_dir: Path) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = logs_dir / f"run_{ts}.txt"

    logger = logging.getLogger("syntx")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)

    return logger


def find_images(images_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts])


def find_prompt(
    image_path: Path, prompts_dir: Path, default_prompt: str, logger
) -> str | None:
    prompt_path = prompts_dir / f"{image_path.stem}.txt"
    if prompt_path.exists():
        text = prompt_path.read_text(encoding="utf-8").strip()
        if text:
            return text
        logger.info(f"Промпт-файл {prompt_path.name} пуст, используем default_prompt")

    if default_prompt:
        return default_prompt

    return None


def move_to(path: Path, target_dir: Path, logger):
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / path.name
    try:
        shutil.move(str(path), str(dest))
    except Exception as e:
        logger.error(f"Не удалось переместить {path} -> {dest}: {e}")


def video_already_done(image_path: Path, videos_dir: Path, cfg: dict) -> bool:
    video_path = videos_dir / f"{image_path.stem}.mp4"
    if not video_path.exists():
        return False
    try:
        verify_downloaded_video(video_path, cfg)
        verify_generated_video_motion(video_path, image_path, cfg)
        return True
    except Exception:
        return False


def fallback_prompt_for_image(image_path: Path, cfg: dict) -> str:
    """Stable non-semantic fallback prompt.

    Syntx sometimes rejects meaningful text while accepting neutral random
    tokens for the same image. This keeps retry behavior deterministic and
    avoids depending on the image subject or location in the text prompt.
    """
    template = str(cfg.get("prompt_fallback_template", "")).strip()
    digest = hashlib.sha256(image_path.stem.encode("utf-8")).hexdigest()
    token = f"{digest[:8]};{digest[8:20]};{digest[20:32]}"
    if template:
        return template.format(stem=image_path.stem, token=token)
    return token


def motion_retry_prompt(prompt_text: str, cfg: dict) -> str:
    suffix = str(
        cfg.get(
            "static_video_retry_prompt",
            (
                "Visible continuous motion starts in the first second. Keep the requested "
                "camera policy while the named subject or environmental action remains "
                "clearly perceptible throughout the shot."
            ),
        )
    ).strip()
    prompt = prompt_text.strip()
    if not suffix or suffix.casefold() in prompt.casefold():
        return prompt
    return f"{prompt} {suffix}".strip()


def build_prompt_attempts(
    cfg: dict, image_path: Path, prompt_text: str
) -> list[tuple[str, str]]:
    normal_count = int(cfg.get("normal_prompt_attempts", 2))
    fallback_count = int(cfg.get("fallback_prompt_attempts", 2))
    attempts: list[tuple[str, str]] = []

    for attempt in range(max(0, normal_count)):
        if attempt == 0:
            attempts.append(("normal", prompt_text))
        else:
            attempts.append(("motion-retry", motion_retry_prompt(prompt_text, cfg)))

    if cfg.get("prompt_fallback_on_error", False):
        fallback = fallback_prompt_for_image(image_path, cfg)
        for _ in range(max(0, fallback_count)):
            attempts.append(("fallback", fallback))

    if not attempts:
        attempts.append(("normal", prompt_text))
    return attempts


def wait_between_actions(cfg: dict, multiplier: float = 1.0) -> None:
    delay = float(cfg.get("action_delay_seconds", 0))
    if delay > 0:
        time.sleep(delay * multiplier)


def type_prompt_like_keyboard(
    page, prompt_box, prompt_text: str, cfg: dict, logger
) -> None:
    mode = str(cfg.get("prompt_input_mode", "keyboard")).strip().lower()
    key_delay_ms = int(cfg.get("keyboard_type_delay_ms", 45))

    prompt_box.click()
    wait_between_actions(cfg, 0.5)

    if cfg.get("clear_prompt_with_keyboard", True):
        page.keyboard.press("Control+A")
        time.sleep(0.15)
        page.keyboard.press("Backspace")
        wait_between_actions(cfg, 0.5)

    if mode == "keyboard":
        try:
            prompt_box.press_sequentially(prompt_text, delay=key_delay_ms)
        except Exception as e:
            logger.info(
                f"press_sequentially не сработал, пробую page.keyboard.type: {e}"
            )
            page.keyboard.type(prompt_text, delay=key_delay_ms)
    elif mode == "type":
        page.keyboard.type(prompt_text, delay=key_delay_ms)
    elif mode == "insert_text":
        page.keyboard.insert_text(prompt_text)
    else:
        prompt_box.fill(prompt_text)

    wait_between_actions(cfg, 0.5)


def press_submit_like_keyboard(page, cfg: dict) -> None:
    wait_between_actions(cfg, 0.5)
    page.keyboard.press("Enter")
    wait_between_actions(cfg)


def wait_for_login(page, profile_is_new: bool, syntx_url: str, logger):
    """При первом запуске (новый профиль) даём пользователю время залогиниться вручную."""
    if not profile_is_new:
        return
    logger.info(
        "Похоже, это первый запуск. Пожалуйста, войдите в аккаунт syntx.ai "
        "в открывшемся окне браузера."
    )
    input(
        ">>> После входа в аккаунт нажмите Enter здесь, в консоли, чтобы продолжить..."
    )


def _locator_exists(page, selector: str | None) -> bool:
    if not selector:
        return False
    try:
        return page.locator(selector).count() > 0
    except Exception:
        return False


def _locator_visible(page, selector: str | None, timeout_ms: int = 500) -> bool:
    if not selector:
        return False
    try:
        page.locator(selector).first.wait_for(state="visible", timeout=timeout_ms)
        return True
    except Exception:
        return False


def _count_locator(page, selector: str | None) -> int:
    if not selector:
        return 0
    try:
        return page.locator(selector).count()
    except Exception:
        return 0


def _wait_for_enabled(locator, timeout_ms: int, label: str):
    deadline = time.time() + timeout_ms / 1000
    locator.wait_for(state="visible", timeout=timeout_ms)
    while time.time() < deadline:
        try:
            if locator.is_enabled():
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"{label} visible, but stayed disabled")


def ensure_generation_model(page, cfg: dict, logger) -> None:
    """Explicitly select and verify Gen-4.5 Image to Video for every attempt."""
    sel = cfg["selectors"]
    target = str(cfg.get("generation_model", "Gen-4.5 Image to Video")).strip()
    select_selector = sel.get(
        "model_select", "[data-cy='ai-model-select-dropdown-menu']"
    )
    option_selector = sel.get(
        "model_option", "[data-cy='ai-model-Gen-4.5 Image to Video']"
    )
    model_select = page.locator(select_selector).first
    model_select.wait_for(state="visible", timeout=20_000)

    if cfg.get("reselect_model_every_attempt", True):
        model_select.locator(".el-select__wrapper").first.click(timeout=10_000)
        option = page.locator(option_selector).first
        option.wait_for(state="visible", timeout=10_000)
        option.click(timeout=10_000)
        page.wait_for_timeout(400)

    selected_text = " ".join(model_select.inner_text().split())
    if target.lower() not in selected_text.lower():
        raise RuntimeError(
            f"Выбрана неверная модель: '{selected_text}'. Ожидалась: '{target}'"
        )
    logger.info(f"Model selected and verified: {target}")


def composer_attachment_count(page, cfg: dict) -> int:
    selector = cfg["selectors"].get(
        "composer_attachment_item", ".chat-input .uploaded-files__item"
    )
    return page.locator(selector).count()


def clear_composer_attachments(page, cfg: dict, logger) -> None:
    sel = cfg["selectors"]
    remove_selector = sel.get(
        "composer_attachment_remove", ".chat-input .uploaded-files__remove"
    )
    count = composer_attachment_count(page, cfg)
    if count == 0:
        return

    logger.warning(f"В форме осталось вложений: {count}; очищаю перед новым кадром")
    for _ in range(count + 2):
        button = page.locator(remove_selector).first
        if button.count() == 0:
            break
        button.click(timeout=5_000)
        page.wait_for_timeout(250)
    if composer_attachment_count(page, cfg) != 0:
        raise RuntimeError("Не удалось очистить старые вложения из формы")


def verify_single_composer_attachment(page, cfg: dict) -> None:
    count = composer_attachment_count(page, cfg)
    if count != 1:
        raise RuntimeError(
            f"Перед отправкой должно быть ровно одно изображение; сейчас вложений: {count}"
        )


def verify_generation_form_ready(page, cfg: dict) -> None:
    sel = cfg["selectors"]
    verify_single_composer_attachment(page, cfg)

    model_text = " ".join(page.locator(sel["model_select"]).first.inner_text().split())
    expected_model = str(cfg.get("generation_model", "Gen-4.5 Image to Video"))
    if expected_model.lower() not in model_text.lower():
        raise RuntimeError(f"Модель изменилась перед отправкой: '{model_text}'")
    if cfg.get("ensure_duration_8s", True) and not _duration_is_8s_v2(page, sel):
        raise RuntimeError("Перед отправкой длительность перестала быть 8 секунд")
    if cfg.get("ensure_generation_ratio", False):
        expected_ratio = str(cfg.get("generation_ratio", "16:9"))
        if not _ratio_is_selected(page, expected_ratio):
            raise RuntimeError(
                f"Перед отправкой формат кадра перестал быть {expected_ratio}"
            )

    errors = page.locator(".runway-settings .el-form-item__error").evaluate_all(
        """(els) => els.filter((el) => {
            const rect = el.getBoundingClientRect();
            const style = getComputedStyle(el);
            return rect.width > 0 && rect.height > 0 && style.display !== 'none' &&
                style.visibility !== 'hidden';
        }).map((el) => (el.innerText || '').trim()).filter(Boolean)"""
    )
    if errors:
        raise RuntimeError(f"Форма не готова к отправке: {' | '.join(errors)}")


def _click_duration_select_v2(page, sel: dict):
    selector = sel.get("duration_select")
    if selector and _locator_visible(page, selector, timeout_ms=1_000):
        page.locator(selector).first.click(timeout=10_000)
        return

    clicked = page.evaluate(
        """() => {
            const visible = (el) => {
                const rect = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);
                return rect.width > 0 && rect.height > 0 &&
                    style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
            };
            const selects = Array.from(document.querySelectorAll('.el-select'));
            const durationSelect = selects.find((el) => {
                const text = (el.innerText || '').replace(/\\s+/g, ' ');
                return visible(el) && /(\\d+(?:[.,]\\d+)?\\s*с|секунд|seconds?|sec)/i.test(text);
            });
            const wrapper = durationSelect?.querySelector('.el-select__wrapper') || durationSelect;
            if (!wrapper) return false;
            wrapper.click();
            return true;
        }"""
    )
    if not clicked:
        raise RuntimeError("Не нашел select таймера на странице")


def _click_visible_duration_option_v2(page, label: str = "8", timeout_ms: int = 5_000):
    """Wait for the animated Element Plus dropdown before choosing duration."""
    deadline = time.time() + timeout_ms / 1000
    last_visible_options: list[str] = []

    while time.time() < deadline:
        result = page.evaluate(
            """(label) => {
                const visible = (el) => {
                    const rect = el.getBoundingClientRect();
                    const style = window.getComputedStyle(el);
                    return rect.width > 0 && rect.height > 0 &&
                        style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
                };
                const items = Array.from(document.querySelectorAll('.el-select-dropdown__item'))
                    .filter(visible);
                const item = items.find((el) => {
                    const text = (el.innerText || '').replace(/\\s+/g, ' ').trim();
                    return new RegExp(`(^|\\\\D)${label}([,.]0)?(\\\\D|$)`).test(text);
                });
                if (!item) {
                    return { clicked: false, visibleOptions: items.map((el) => (el.innerText || '').trim()) };
                }
                item.click();
                return { clicked: true, text: (item.innerText || '').trim() };
            }""",
            label,
        )
        if result.get("clicked"):
            return result.get("text")
        last_visible_options = result.get("visibleOptions") or []
        page.wait_for_timeout(200)

    raise RuntimeError(
        f"Не нашел видимую опцию таймера '{label}' за {timeout_ms / 1000:.1f} сек. "
        f"Видимые опции: {last_visible_options}"
    )


def _duration_is_8s_v2(page, sel: dict) -> bool:
    selector = sel.get(
        "duration_value_8s",
        ".form-settings__display:has-text('8.0'), .el-select__placeholder:has-text('8 секунд')",
    )
    if _locator_visible(page, selector, timeout_ms=800):
        return True
    return bool(
        page.evaluate(
            """() => Array.from(document.querySelectorAll('.el-select'))
                .some((el) => {
                    const rect = el.getBoundingClientRect();
                    const style = window.getComputedStyle(el);
                    const visible = rect.width > 0 && rect.height > 0 &&
                        style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
                    const text = (el.innerText || '').replace(/\\s+/g, ' ');
                    return visible && /(8(?:[.,]0)?\\s*с|8\\s*секунд|8\\s*(seconds?|sec))/i.test(text);
                })"""
        )
    )


def _ratio_is_selected(page, target: str) -> bool:
    return bool(
        page.evaluate(
            r"""(target) => Array.from(document.querySelectorAll('.el-select'))
                .some((el) => {
                    const rect = el.getBoundingClientRect();
                    const style = window.getComputedStyle(el);
                    const visible = rect.width > 0 && rect.height > 0 &&
                        style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
                    const text = (el.innerText || '').replace(/\s+/g, ' ');
                    return visible && text.includes(target);
                })""",
            target,
        )
    )


def _click_ratio_select(page, sel: dict) -> None:
    selector = sel.get("ratio_select")
    if selector and _locator_visible(page, selector, timeout_ms=1_000):
        page.locator(selector).first.click(timeout=10_000)
        return
    clicked = page.evaluate(
        r"""() => {
            const visible = (el) => {
                const rect = el.getBoundingClientRect();
                const style = getComputedStyle(el);
                return rect.width > 0 && rect.height > 0 &&
                    style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
            };
            const select = Array.from(document.querySelectorAll('.el-select')).find((el) =>
                visible(el) && /\d+\s*:\s*\d+/.test((el.innerText || '').replace(/\s+/g, ' '))
            );
            const wrapper = select?.querySelector('.el-select__wrapper') || select;
            if (!wrapper) return false;
            wrapper.click();
            return true;
        }"""
    )
    if not clicked:
        raise RuntimeError("Не нашел select формата кадра на странице")


def _click_visible_ratio_option(page, target: str, timeout_ms: int = 5_000) -> str:
    deadline = time.time() + timeout_ms / 1000
    last_visible_options: list[str] = []
    while time.time() < deadline:
        result = page.evaluate(
            r"""(target) => {
                const visible = (el) => {
                    const rect = el.getBoundingClientRect();
                    const style = getComputedStyle(el);
                    return rect.width > 0 && rect.height > 0 &&
                        style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
                };
                const items = Array.from(document.querySelectorAll('.el-select-dropdown__item'))
                    .filter(visible);
                const normalized = target.replace(/\s+/g, '');
                const item = items.find((el) =>
                    (el.innerText || '').replace(/\s+/g, '').includes(normalized)
                );
                if (!item) {
                    return {clicked: false, visibleOptions: items.map((el) => (el.innerText || '').trim())};
                }
                item.click();
                return {clicked: true, text: (item.innerText || '').trim()};
            }""",
            target,
        )
        if result.get("clicked"):
            return str(result.get("text", target))
        last_visible_options = result.get("visibleOptions") or []
        page.wait_for_timeout(200)
    raise RuntimeError(
        f"Не нашел формат кадра '{target}'. Видимые опции: {last_visible_options}"
    )


def ensure_generation_settings(page, cfg: dict, logger):
    """Select and verify the requested frame ratio and an eight-second source clip."""
    sel = cfg["selectors"]

    target_ratio = str(cfg.get("generation_ratio", "16:9"))
    if cfg.get("ensure_generation_ratio", False):
        if _ratio_is_selected(page, target_ratio):
            logger.info(f"Ratio checked: {target_ratio}")
        else:
            logger.info(f"Ratio is not {target_ratio}, switching...")
            _click_ratio_select(page, sel)
            page.wait_for_timeout(300)
            chosen_ratio = _click_visible_ratio_option(
                page,
                target_ratio,
                timeout_ms=int(cfg.get("ratio_option_wait_seconds", 6) * 1000),
            )
            logger.info(f"Ratio option clicked: {chosen_ratio}")
            page.wait_for_timeout(500)
            if not _ratio_is_selected(page, target_ratio):
                raise RuntimeError(
                    f"Нажал формат {target_ratio}, но UI не подтвердил выбранное значение"
                )
    elif cfg.get("check_ratio_16_9", True):
        if _ratio_is_selected(page, "16:9"):
            logger.info("Ratio checked: 16:9")
        else:
            logger.warning("Ratio 16:9 is not visible; keeping the current value")

    if cfg.get("ensure_duration_8s", True):
        if _duration_is_8s_v2(page, sel):
            logger.info("Duration checked: 8 seconds")
            return

        logger.info("Duration is not 8 seconds, switching...")
        _click_duration_select_v2(page, sel)
        page.wait_for_timeout(300)
        chosen = _click_visible_duration_option_v2(
            page,
            "8",
            timeout_ms=int(cfg.get("duration_option_wait_seconds", 6) * 1000),
        )
        logger.info(f"Duration option clicked: {chosen}")
        page.wait_for_timeout(500)
        if not _duration_is_8s_v2(page, sel):
            raise RuntimeError("Нажал 8 секунд, но UI не подтвердил значение 8 секунд")
        logger.info("Duration switched to 8 seconds")


def _open_upload_entry(page, sel: dict, cfg: dict, logger):
    """Open attach UI. If the button opens native chooser directly, return it."""
    if _locator_visible(page, sel.get("attach_modal"), timeout_ms=700):
        return None

    button = page.locator(sel["attach_button"]).first
    _wait_for_enabled(
        button, cfg.get("attach_button_wait_seconds", 20) * 1000, "attach button"
    )

    try:
        with page.expect_file_chooser(
            timeout=cfg.get("file_chooser_probe_seconds", 4) * 1000
        ) as fc_info:
            button.click()
        logger.info("Attach button opened native file chooser")
        return fc_info.value
    except PWTimeout:
        logger.info("Attach modal opened")
        return None


def _select_uploaded_tab(page, sel: dict, logger) -> None:
    selector = sel.get(
        "uploaded_tab_button", "button.attach-modal__mode-tab:has-text('Загруженные')"
    )
    if not _locator_visible(page, selector, timeout_ms=2_000):
        return
    tab = page.locator(selector).first
    try:
        class_name = tab.get_attribute("class") or ""
        if "active" in class_name:
            logger.info("Upload modal tab already selected: Загруженные")
            return
    except Exception:
        pass
    tab.click()
    logger.info("Upload modal tab selected: Загруженные")
    page.wait_for_timeout(500)


def _set_file_input_if_present(page, sel: dict, image_path: Path, logger) -> bool:
    selectors = [
        sel.get("modal_file_input"),
        sel.get("file_input"),
        "input[type='file']",
    ]
    for selector in selectors:
        if not selector or not _locator_exists(page, selector):
            continue
        try:
            page.locator(selector).first.set_input_files(str(image_path))
            logger.info(f"File set through input: {selector}")
            return True
        except Exception as e:
            logger.info(f"File input failed ({selector}): {e}")
    return False


def _choose_file_from_modal_control(
    page, sel: dict, cfg: dict, image_path: Path, logger
) -> bool:
    selector = sel.get(
        "modal_upload_control",
        ".attach-modal button:has-text('Загруз'), .attach-modal button:has-text('Upload'), "
        ".attach-modal .el-upload, .attach-modal label",
    )
    if not selector or not _locator_exists(page, selector):
        return False
    control = page.locator(selector).first
    try:
        with page.expect_file_chooser(
            timeout=cfg.get("file_chooser_probe_seconds", 4) * 1000
        ) as fc_info:
            control.click()
        fc_info.value.set_files(str(image_path))
        logger.info("File set through modal file chooser")
        return True
    except Exception as e:
        logger.info(f"Modal file chooser failed: {e}")
        return False


def _wait_for_upload_accepted(
    page, sel: dict, cfg: dict, before_count: int, image_path: Path, logger
) -> None:
    timeout_seconds = cfg.get("upload_wait_seconds", 60)
    deadline = time.time() + timeout_seconds
    asset_selector = sel.get(
        "uploaded_asset",
        ".attach-modal img, .attach-modal video, .attach-modal__item, .attach-modal__asset, .el-upload-list__item",
    )
    progress_selector = sel.get(
        "upload_progress",
        ".attach-modal .el-loading-mask, .attach-modal [class*='progress'], .attach-modal [class*='uploading']",
    )
    attached_selector = sel.get(
        "attached_image_preview",
        ".prompt-attachments img, .chat-input img, .upload-actions img, .attachment img",
    )

    last_count = before_count
    while time.time() < deadline:
        if _locator_visible(
            page, sel.get("crop_dialog_confirm_button"), timeout_ms=300
        ):
            logger.info("Upload accepted: crop dialog is visible")
            return

        if _locator_visible(page, attached_selector, timeout_ms=300):
            logger.info("Upload accepted: attachment preview is visible")
            return

        current_count = _count_locator(page, asset_selector)
        if current_count > before_count:
            logger.info(f"Uploaded asset appeared: {before_count} -> {current_count}")
            try:
                page.locator(asset_selector).last.click()
                logger.info("Clicked latest uploaded asset")
            except Exception as e:
                logger.info(f"Latest uploaded asset click skipped: {e}")
            page.wait_for_timeout(
                int(cfg.get("post_upload_settle_seconds", 1.0) * 1000)
            )
            return

        filename_selector = f"text={image_path.name}"
        if _locator_visible(page, filename_selector, timeout_ms=300):
            logger.info(f"Upload accepted: file name visible ({image_path.name})")
            return

        if current_count != last_count:
            logger.info(f"Waiting upload assets: {last_count} -> {current_count}")
            last_count = current_count

        if _locator_visible(page, progress_selector, timeout_ms=300):
            page.wait_for_timeout(700)
        else:
            page.wait_for_timeout(500)

    raise TimeoutError(
        f"Файл {image_path.name} не появился в UI после загрузки за {timeout_seconds} секунд"
    )


def attach_image_reliable(page, cfg: dict, image_path: Path, logger):
    """Attach image reliably: uploaded tab -> file input/chooser -> UI confirmation."""
    sel = cfg["selectors"]
    asset_selector = sel.get(
        "uploaded_asset",
        ".attach-modal img, .attach-modal video, .attach-modal__item, .attach-modal__asset, .el-upload-list__item",
    )
    before_count = _count_locator(page, asset_selector)

    file_chooser = _open_upload_entry(page, sel, cfg, logger)
    if file_chooser:
        file_chooser.set_files(str(image_path))
        logger.info("File set through direct file chooser")
    else:
        _select_uploaded_tab(page, sel, logger)
        if not _set_file_input_if_present(page, sel, image_path, logger):
            if not _choose_file_from_modal_control(page, sel, cfg, image_path, logger):
                raise RuntimeError(
                    "Не нашел способ загрузить файл: нет input[type=file] и не открылся file chooser"
                )

    _wait_for_upload_accepted(page, sel, cfg, before_count, image_path, logger)


def handle_crop_dialog_if_present(page, sel, wait_seconds: int, logger):
    """Иногда после прикрепления картинки всплывает окно
    "Настройка изображений" с кнопкой "Подтвердить". Если оно
    появилось - подтверждаем, если нет - просто идём дальше."""
    try:
        confirm_btn = page.locator(sel["crop_dialog_confirm_button"]).first
        confirm_btn.wait_for(state="visible", timeout=wait_seconds * 1000)
        logger.info("Появилось окно 'Настройка изображений', подтверждаю...")
        confirm_btn.click()
    except PWTimeout:
        pass  # окно не появилось - и не нужно


BOT_MESSAGE_SELECTOR = ".chat-message[data-is-bot='true'][data-id]"


def bot_message_ids(page) -> tuple[str, ...]:
    """Return stable server message IDs in their current DOM order."""
    values = page.locator(BOT_MESSAGE_SELECTOR).evaluate_all(
        "(els) => els.map((el) => el.getAttribute('data-id')).filter(Boolean)"
    )
    return tuple(str(value) for value in values)


def _new_bot_message_ids(
    before_ids: tuple[str, ...], current_ids: tuple[str, ...]
) -> list[str]:
    """Ignore older messages that the virtualized chat may load after submission."""
    before = set(before_ids)
    numeric_before = [int(value) for value in before_ids if value.isdigit()]
    max_before = max(numeric_before) if numeric_before else None
    result: list[str] = []

    for message_id in current_ids:
        if message_id in before:
            continue
        if (
            max_before is not None
            and message_id.isdigit()
            and int(message_id) <= max_before
        ):
            continue
        result.append(message_id)
    return result


def _bot_message_state(page, message_id: str) -> dict | None:
    message = page.locator(f'{BOT_MESSAGE_SELECTOR}[data-id="{message_id}"]')
    if message.count() == 0:
        return None

    return message.last.evaluate(
        """(card) => {
            const visible = (el) => {
                const rect = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);
                return rect.width > 0 && rect.height > 0 &&
                    style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0';
            };
            const errors = Array.from(card.querySelectorAll(
                '.message-error, .el-alert--error, [data-status="failed"]'
            )).filter(visible);
            const video = card.querySelector('video');
            const source = card.querySelector('video source[src], video[src]');
            const download = card.querySelector('button[data-cy="download-file-btn"]');
            const skeleton = Boolean(card.querySelector('.el-skeleton, .bot-video-item__skeleton'));
            const videoUrl = source
                ? (source.currentSrc || source.src || source.getAttribute('src') || '')
                : (video ? (video.currentSrc || video.src || '') : '');
            const videoReady = Boolean(video && !skeleton && (
                videoUrl || video.readyState >= 2 || (Number.isFinite(video.duration) && video.duration > 0)
            ));
            return {
                error: errors.length > 0,
                errorText: errors.map((el) => (el.innerText || '').trim()).filter(Boolean).join(' | '),
                videoUrl,
                videoReady,
                downloadReady: Boolean(download && visible(download)),
                skeleton,
                text: (card.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 240),
            };
        }"""
    )


def _find_message_record(value, message_id: str) -> dict | None:
    if isinstance(value, dict):
        if str(value.get("id", "")) == message_id and "message_object" in value:
            return value
        for child in value.values():
            found = _find_message_record(child, message_id)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_message_record(child, message_id)
            if found is not None:
                return found
    return None


def parse_generation_api_status(
    messages_payload, inprogress_payload, message_id: str
) -> dict:
    """Normalize the private chat status responses without coupling callers to JSON shape."""
    record = _find_message_record(messages_payload, message_id)
    if record is None:
        return {"status": "missing", "message_id": message_id}

    objects = record.get("message_object") or []
    for item in objects:
        if item.get("object_type") == "error" and item.get("completed"):
            return {
                "status": "rejected",
                "message_id": message_id,
                "detail": item.get("object_text") or "Video generation failed",
                "created_at": item.get("created_at") or record.get("created_at"),
                "updated_at": item.get("updated_at") or record.get("updated_at"),
            }

    video = next((item for item in objects if item.get("object_type") == "video"), None)
    if video and video.get("completed") and video.get("object_url"):
        return {
            "status": "ready",
            "message_id": message_id,
            "video_url": video["object_url"],
            "created_at": video.get("created_at") or record.get("created_at"),
            "updated_at": video.get("updated_at") or record.get("updated_at"),
        }

    progress_items = inprogress_payload if isinstance(inprogress_payload, list) else []
    progress = next(
        (
            item
            for item in progress_items
            if str(item.get("message_id", "")) == message_id
        ),
        None,
    )
    return {
        "status": "pending",
        "message_id": message_id,
        "task_id": progress.get("task_id") if progress else None,
        "inprogress": progress is not None,
        "created_at": (
            (progress or {}).get("created_at")
            or (video or {}).get("created_at")
            or record.get("created_at")
        ),
        "updated_at": (video or {}).get("updated_at") or record.get("updated_at"),
    }


def _iso_age_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - parsed).total_seconds())
    except (TypeError, ValueError):
        return None


def _syntx_api_get(page, path: str) -> object:
    token = page.evaluate("localStorage.getItem('auth_token')")
    if not token:
        raise RuntimeError("Не найден auth_token для проверки статуса SYNTX")
    response = page.context.request.get(
        f"https://api.syntx.ai{path}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Referer": "https://syntx.ai/",
        },
        timeout=30_000,
        fail_on_status_code=False,
    )
    try:
        if response.status != 200:
            raise RuntimeError(f"SYNTX status API returned HTTP {response.status}")
        return response.json()
    finally:
        response.dispose()


def fetch_generation_api_status(page, cfg: dict, message_id: str) -> dict:
    chat_uid = str(cfg["syntx_url"]).rstrip("/").split("/")[-1]
    page_size = int(cfg.get("status_api_page_size", 100))
    messages = _syntx_api_get(
        page, f"/api/v1/chats/{chat_uid}/messages?page_size={page_size}"
    )
    inprogress = _syntx_api_get(page, f"/api/v1/chats/{chat_uid}/inprogress")
    return parse_generation_api_status(messages, inprogress, message_id)


def wait_for_existing_generation_result(
    page,
    cfg: dict,
    message_id: str,
    logger,
    image_path: Path | None = None,
) -> GenerationResult:
    """Watch one exact card until ready/error, refreshing stale UI via the status API."""
    poll_interval = float(
        cfg.get("error_poll_interval_seconds", cfg.get("poll_interval_seconds", 5))
    )
    api_interval = float(cfg.get("status_api_poll_seconds", 15))
    reload_interval = float(cfg.get("generation_page_reload_minutes", 5)) * 60
    no_task_limit = float(cfg.get("orphan_without_task_minutes", 6)) * 60
    active_task_limit = float(cfg.get("active_task_stall_minutes", 30)) * 60
    missing_limit = float(cfg.get("missing_generation_minutes", 10)) * 60
    api_enabled = bool(cfg.get("status_api_enabled", True))
    started_waiting = time.time()
    next_api_check = 0.0
    next_reload = time.time() + reload_interval
    last_status_log = 0.0

    while True:
        state = _bot_message_state(page, message_id)
        if state is not None:
            if state["error"]:
                detail = (
                    state["errorText"] or state["text"] or "Video generation failed"
                )
                raise GenerationRejectedError(
                    f"Текущий запрос отклонён в карточке data-id={message_id}: {detail}"
                )
            if state["videoUrl"] or state["videoReady"] or state["downloadReady"]:
                result = GenerationResult(message_id, state["videoUrl"])
                if image_path is not None:
                    save_pending_download(cfg, image_path, result)
                logger.info(
                    f"Current generation is ready in the page: data-id={message_id}, "
                    f"download_button={state['downloadReady']}"
                )
                return result

        now = time.time()
        if api_enabled and now >= next_api_check:
            next_api_check = now + api_interval
            try:
                api_status = fetch_generation_api_status(page, cfg, message_id)
                status = api_status["status"]
                if status == "ready":
                    result = GenerationResult(message_id, api_status["video_url"])
                    if image_path is not None:
                        save_pending_download(cfg, image_path, result)
                    logger.info(
                        f"Generation ready according to SYNTX API: data-id={message_id}"
                    )
                    return result
                if status == "rejected":
                    raise GenerationRejectedError(
                        f"SYNTX API отклонил data-id={message_id}: {api_status.get('detail', '')}"
                    )

                age = _iso_age_seconds(api_status.get("created_at"))
                if (
                    status == "pending"
                    and api_status.get("inprogress")
                    and not api_status.get("task_id")
                ):
                    if age is not None and age >= no_task_limit:
                        raise GenerationStuckError(
                            f"Карточка data-id={message_id} не получила task_id за {age / 60:.1f} мин"
                        )
                if (
                    status == "pending"
                    and api_status.get("task_id")
                    and age is not None
                    and age >= active_task_limit
                ):
                    raise GenerationStuckError(
                        f"Задача data-id={message_id}, task_id={api_status['task_id']} "
                        f"не завершилась за {age / 60:.1f} мин"
                    )
                if (
                    status == "pending"
                    and not api_status.get("inprogress")
                    and now - started_waiting >= missing_limit
                ):
                    raise GenerationStuckError(
                        f"Карточка data-id={message_id} больше не числится в inprogress SYNTX"
                    )
                if status == "missing" and now - started_waiting >= missing_limit:
                    raise GenerationStuckError(
                        f"Карточка data-id={message_id} исчезла из статуса SYNTX"
                    )

                if now - last_status_log >= 60:
                    task_label = api_status.get("task_id") or "ещё не назначен"
                    age_label = (
                        f", возраст {age / 60:.1f} мин" if age is not None else ""
                    )
                    logger.info(
                        f"Generation still pending: data-id={message_id}, task_id={task_label}{age_label}"
                    )
                    last_status_log = now
            except (GenerationRejectedError, GenerationStuckError):
                raise
            except Exception as error:
                if now - last_status_log >= 60:
                    logger.warning(f"Не удалось проверить статус через API: {error}")
                    last_status_log = now

        if now >= next_reload:
            logger.info(
                f"Generation data-id={message_id} всё ещё ожидается; обновляю страницу и продолжаю наблюдение"
            )
            try:
                page.reload(wait_until="domcontentloaded", timeout=60_000)
                page.locator(cfg["selectors"]["prompt_textarea"]).first.wait_for(
                    state="visible", timeout=30_000
                )
            except Exception as error:
                logger.warning(
                    f"Страница не успела обновиться, наблюдение data-id={message_id} продолжается: {error}"
                )
            next_reload = time.time() + reload_interval

        time.sleep(poll_interval)


def wait_for_generation_result(
    page,
    cfg: dict,
    bot_ids_before: tuple[str, ...],
    logger,
    image_path: Path | None = None,
) -> GenerationResult:
    """Discover the new bot card, persist it, then monitor only that card."""
    discovery_timeout = float(cfg.get("message_discovery_timeout_seconds", 120))
    poll_interval = float(
        cfg.get("error_poll_interval_seconds", cfg.get("poll_interval_seconds", 5))
    )
    deadline = time.time() + discovery_timeout

    while time.time() < deadline:
        try:
            current_ids = bot_message_ids(page)
        except Exception:
            time.sleep(poll_interval)
            continue
        new_ids = _new_bot_message_ids(bot_ids_before, current_ids)
        if new_ids:
            message_id = new_ids[-1]
            logger.info(f"Current generation card detected: data-id={message_id}")
            if image_path is not None:
                save_pending_download(
                    cfg, image_path, GenerationResult(message_id=message_id)
                )
            return wait_for_existing_generation_result(
                page, cfg, message_id, logger, image_path=image_path
            )
        time.sleep(poll_interval)

    raise GenerationStuckError(
        f"После отправки за {discovery_timeout:.0f} сек не появилась новая bot-карточка"
    )


def verify_downloaded_video(path: Path, cfg: dict) -> None:
    min_size = int(cfg.get("min_video_file_size_bytes", 50_000))
    if not path.exists():
        raise RuntimeError(f"Видео не появилось на диске: {path}")
    size = path.stat().st_size
    if size < min_size:
        raise RuntimeError(
            f"Видео скачалось слишком маленьким файлом ({size} байт): {path}"
        )
    with path.open("rb") as video_file:
        header = video_file.read(64)
    if b"ftyp" not in header:
        raise RuntimeError(
            f"Скачанный файл не похож на MP4 (нет сигнатуры ftyp): {path}"
        )


def verify_generated_video_motion(
    video_path: Path,
    image_path: Path,
    cfg: dict,
    logger=None,
):
    if not bool(cfg.get("static_video_detection_enabled", True)):
        return None
    metrics = analyze_candidate(
        video_path.stem,
        video_path,
        image_path,
        target_duration=float(cfg.get("static_video_target_duration_seconds", 8.0)),
        sample_fps=float(cfg.get("static_video_sample_fps", 2.0)),
        require_motion=True,
        minimum_motion_delta=float(cfg.get("static_video_min_motion_delta", 0.0025)),
        minimum_motion_range=float(cfg.get("static_video_min_motion_range", 0.008)),
        minimum_active_motion_ratio=float(
            cfg.get("static_video_min_active_motion_ratio", 0.01)
        ),
    )
    if "static_video" in metrics.reasons:
        raise StaticVideoError(
            "Downloaded video is effectively static "
            f"(p95 delta={metrics.motion_p95_delta:.6f}, "
            f"range={metrics.motion_range_delta:.6f}, "
            f"active area={metrics.active_motion_ratio:.2%})"
        )
    if logger is not None:
        logger.info(
            "Motion check passed: "
            f"score={metrics.motion_score:.1f}, "
            f"active area={metrics.active_motion_ratio:.2%}"
        )
    return metrics


def archive_static_video(path: Path, cfg: dict, logger) -> Path | None:
    if not path.exists():
        return None
    configured = str(cfg.get("static_video_rejected_dir", "")).strip()
    target_dir = Path(configured) if configured else path.parent / "rejected_static"
    if not target_dir.is_absolute():
        target_dir = BASE_DIR / target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = target_dir / f"{path.stem}-static-{timestamp}{path.suffix}"
    counter = 1
    while target.exists():
        target = target_dir / f"{path.stem}-static-{timestamp}-{counter:02d}{path.suffix}"
        counter += 1
    try:
        path.replace(target)
        logger.warning(f"Static video archived for inspection: {target}")
        return target
    except OSError as error:
        logger.warning(f"Could not archive static video {path}: {error}; deleting it")
        path.unlink(missing_ok=True)
        return None


def pending_record_path(cfg: dict, image_path: Path) -> Path:
    return (
        BASE_DIR
        / cfg.get("pending_downloads_dir", "pending_downloads")
        / f"{image_path.stem}.json"
    )


def save_pending_download(
    cfg: dict, image_path: Path, result: GenerationResult
) -> Path:
    record_path = pending_record_path(cfg, image_path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_name": image_path.name,
        "message_id": result.message_id,
        "video_url": result.video_url,
        "bot_ids_before": list(result.bot_ids_before),
        "phase": (
            "ready"
            if result.video_url
            else "generating"
            if result.message_id
            else "submitted"
        ),
        "created_at": datetime.now().isoformat(),
    }
    temp_path = record_path.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp_path.replace(record_path)
    return record_path


def load_pending_download(cfg: dict, image_path: Path) -> GenerationResult | None:
    record_path = pending_record_path(cfg, image_path)
    if not record_path.exists():
        return None
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    message_id = str(payload.get("message_id", "")).strip()
    video_url = str(payload.get("video_url", "")).strip()
    raw_before = payload.get("bot_ids_before")
    has_submission_cursor = isinstance(raw_before, list)
    bot_ids_before = (
        tuple(str(value) for value in raw_before) if has_submission_cursor else ()
    )
    if not message_id and not has_submission_cursor:
        raise RuntimeError(f"Повреждён журнал готового видео: {record_path}")
    return GenerationResult(
        message_id=message_id,
        video_url=video_url,
        bot_ids_before=bot_ids_before,
    )


def clear_pending_download(cfg: dict, image_path: Path) -> None:
    record_path = pending_record_path(cfg, image_path)
    if record_path.exists():
        record_path.unlink()


def _commit_download(temp_path: Path, dest_path: Path, cfg: dict, logger) -> Path:
    verify_downloaded_video(temp_path, cfg)
    if dest_path.exists():
        dest_path.unlink()
    temp_path.replace(dest_path)
    verify_downloaded_video(dest_path, cfg)
    logger.info(
        f"Download saved and verified: {dest_path} ({dest_path.stat().st_size} bytes)"
    )
    return dest_path


def _download_from_video_url(
    page, cfg: dict, video_url: str, dest_path: Path, logger
) -> Path:
    timeout_ms = int(float(cfg.get("download_request_timeout_seconds", 120)) * 1000)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if temp_path.exists():
        temp_path.unlink()

    response = page.context.request.get(
        video_url, timeout=timeout_ms, fail_on_status_code=False
    )
    try:
        if response.status not in (200, 206):
            raise RuntimeError(f"HTTP {response.status} при скачивании {video_url}")
        body = response.body()
    finally:
        response.dispose()

    temp_path.write_bytes(body)
    logger.info(f"Direct MP4 response received: {len(body)} bytes")
    return _commit_download(temp_path, dest_path, cfg, logger)


def _download_from_exact_button(
    page,
    cfg: dict,
    message_id: str,
    dest_path: Path,
    logger,
) -> Path:
    message = page.locator(f'{BOT_MESSAGE_SELECTOR}[data-id="{message_id}"]')
    button = message.locator('button[data-cy="download-file-btn"]').first
    button.wait_for(state="visible", timeout=5_000)
    button.scroll_into_view_if_needed(timeout=5_000)
    wait_ms = int(float(cfg.get("download_wait_seconds", 30)) * 1000)

    with page.expect_download(timeout=wait_ms) as download_info:
        try:
            button.click(timeout=5_000)
        except Exception:
            button.click(timeout=5_000, force=True)

    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if temp_path.exists():
        temp_path.unlink()
    download_info.value.save_as(str(temp_path))
    logger.info(f"Browser download received from exact card data-id={message_id}")
    return _commit_download(temp_path, dest_path, cfg, logger)


def download_ready_video(
    page,
    cfg: dict,
    dest_path: Path,
    result: GenerationResult,
    logger,
) -> Path:
    attempts = max(
        1, int(cfg.get("download_attempts", cfg.get("download_click_attempts", 6)))
    )
    retry_delay = float(cfg.get("download_retry_delay_seconds", 3.0))
    retry_forever = bool(cfg.get("download_retry_forever", True))
    cycle_delay = float(cfg.get("download_cycle_delay_seconds", 30))
    reload_every = max(1, int(cfg.get("download_reload_every_cycles", 2)))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    current_result = result
    cycle = 0

    while True:
        if page.is_closed():
            raise RuntimeError("Вкладка браузера закрылась во время скачивания")
        cycle += 1
        for attempt in range(1, attempts + 1):
            logger.info(
                f"Download attempt {attempt}/{attempts}, cycle {cycle}, "
                f"exact card data-id={current_result.message_id}"
            )
            if current_result.video_url:
                try:
                    return _download_from_video_url(
                        page, cfg, current_result.video_url, dest_path, logger
                    )
                except Exception as error:
                    last_error = error
                    logger.warning(f"Direct MP4 download failed: {error}")

            try:
                return _download_from_exact_button(
                    page, cfg, current_result.message_id, dest_path, logger
                )
            except Exception as error:
                last_error = error
                logger.warning(f"Exact-card download button failed: {error}")

            time.sleep(retry_delay)

        if not retry_forever:
            break

        logger.warning(
            f"Готовое видео data-id={current_result.message_id} пока не скачалось; "
            f"не перехожу к следующему кадру и повторю цикл через {cycle_delay:.0f} сек"
        )
        if cfg.get("status_api_enabled", True):
            try:
                api_status = fetch_generation_api_status(
                    page, cfg, current_result.message_id
                )
                if api_status.get("status") == "ready" and api_status.get("video_url"):
                    current_result = GenerationResult(
                        current_result.message_id, api_status["video_url"]
                    )
                    logger.info("Download URL refreshed through SYNTX API")
            except Exception as error:
                logger.warning(
                    f"Не удалось обновить ссылку скачивания через API: {error}"
                )

        if cycle % reload_every == 0:
            try:
                page.reload(wait_until="domcontentloaded", timeout=60_000)
            except Exception as error:
                logger.warning(f"Не удалось обновить страницу скачивания: {error}")
        time.sleep(cycle_delay)

    raise RuntimeError(
        f"Не удалось скачать готовое видео data-id={result.message_id} после {attempts} попыток: {last_error}"
    )


def _prepare_generation_attempt(
    page, cfg: dict, image_path: Path, prompt_text: str, logger
) -> None:
    sel = cfg["selectors"]
    ensure_generation_model(page, cfg, logger)
    clear_composer_attachments(page, cfg, logger)
    ensure_generation_settings(page, cfg, logger)
    wait_between_actions(cfg)

    logger.info("Uploading image...")
    attach_image_reliable(page, cfg, image_path, logger)
    wait_between_actions(cfg)

    handle_crop_dialog_if_present(page, sel, cfg["crop_dialog_wait_seconds"], logger)
    wait_between_actions(cfg)
    verify_single_composer_attachment(page, cfg)
    logger.info("Attachment checked: exactly one image")

    logger.info("Prompt typing...")
    prompt_box = page.locator(sel["prompt_textarea"]).first
    prompt_box.wait_for(state="visible", timeout=20_000)
    type_prompt_like_keyboard(page, prompt_box, prompt_text, cfg, logger)
    verify_generation_form_ready(page, cfg)
    logger.info(
        "Generation form verified: model, image, duration, and validation state"
    )


def prepare_generation_attempt_reliably(
    page,
    cfg: dict,
    image_path: Path,
    prompt_text: str,
    logger,
) -> None:
    attempts = int(cfg.get("preparation_attempts", 3))
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            _prepare_generation_attempt(page, cfg, image_path, prompt_text, logger)
            return
        except Exception as error:
            last_error = error
            logger.warning(
                f"Подготовка страницы не удалась ({attempt}/{attempts}); запрос генерации ещё не отправлен: {error}"
            )
            if attempt < attempts:
                page.reload(wait_until="domcontentloaded")
                wait_between_actions(
                    cfg, float(cfg.get("reload_delay_multiplier", 2.0))
                )

    raise PreparationFailedError(
        f"Не удалось подготовить страницу после {attempts} попыток; генерация не запускалась: {last_error}"
    )


def process_image(page, cfg: dict, image_path: Path, prompt_text: str, logger) -> Path:
    """Submit a frame, retry server orphans, then verify its exact MP4 on disk."""
    videos_dir = BASE_DIR / cfg["output_dir"]
    orphan_retries = max(0, int(cfg.get("orphan_retries_per_prompt", 0)))

    for submission in range(1, orphan_retries + 2):
        prepare_generation_attempt_reliably(page, cfg, image_path, prompt_text, logger)

        bot_ids_before = bot_message_ids(page)
        logger.info(
            f"Bot-message cursor captured before submit: {bot_ids_before[-1] if bot_ids_before else 'empty'}"
        )
        save_pending_download(
            cfg,
            image_path,
            GenerationResult(message_id="", bot_ids_before=bot_ids_before),
        )
        logger.info("Pre-submit chat cursor saved to disk")
        logger.info("Generating video...")
        press_submit_like_keyboard(page, cfg)

        try:
            result = wait_for_generation_result(
                page,
                cfg,
                bot_ids_before,
                logger,
                image_path=image_path,
            )
        except GenerationRejectedError:
            clear_pending_download(cfg, image_path)
            raise
        except GenerationStuckError as error:
            if submission > orphan_retries:
                raise
            clear_pending_download(cfg, image_path)
            logger.warning(
                f"SYNTX не запустил задачу ({error}). Повторяю тот же промпт "
                f"и то же изображение: {submission}/{orphan_retries}."
            )
            try:
                page.reload(wait_until="domcontentloaded", timeout=60_000)
            except Exception as reload_error:
                logger.warning(f"Страница не обновилась перед повтором: {reload_error}")
            wait_between_actions(cfg, float(cfg.get("retry_delay_multiplier", 2.0)))
            continue

        record_path = save_pending_download(cfg, image_path, result)
        logger.info(
            f"Видео готово в data-id={result.message_id}; URL сохранён в "
            f"{record_path.name}, скачиваю..."
        )
        wait_between_actions(cfg)

        dest_path = videos_dir / f"{image_path.stem}.mp4"
        try:
            download_ready_video(page, cfg, dest_path, result, logger)
        except Exception as error:
            raise DownloadPendingError(
                f"Видео уже сгенерировано (data-id={result.message_id}), но пока не скачано. "
                f"Повторная генерация запрещена; журнал: {record_path}. Причина: {error}"
            ) from error

        clear_pending_download(cfg, image_path)
        wait_between_actions(cfg)
        return dest_path

    raise RuntimeError("Недостижимое состояние обработки изображения")


def resolve_browser_channel(cfg: dict, logger) -> str | None:
    """Возвращает channel для Playwright ('msedge', 'chrome' и т.д.),
    либо None (тогда используется встроенный Chromium).

    Через channel Playwright запускает РЕАЛЬНО установленный на ПК
    браузер (Edge есть на любом Windows из коробки) - это официально
    поддерживаемый и надёжный способ, в отличие от указания пути к exe
    руками."""
    raw = str(cfg.get("browser_channel", "")).strip().lower()
    if raw in ("", "chromium"):
        return None
    return raw


def find_chrome_exe() -> str | None:
    import os

    candidates = [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def ensure_chrome_with_debug_port(port: int, logger) -> None:
    """Закрывает уже запущенный Chrome (если есть) и открывает его снова
    с включённым флагом удалённого управления, используя ваш обычный
    профиль. После этого Playwright сможет подключиться к нему и
    работать в вашем настоящем, уже залогиненном браузере."""
    import subprocess

    chrome_exe = find_chrome_exe()
    if not chrome_exe:
        raise FileNotFoundError(
            "Не найден chrome.exe в стандартных папках установки. "
            "Убедитесь, что Google Chrome установлен, либо переключите "
            "connection_mode на 'new_browser' в config.json."
        )

    logger.info("Закрываю текущий Chrome, чтобы включить удалённое управление...")
    subprocess.run(
        ["taskkill", "/F", "/IM", "chrome.exe", "/T"],
        capture_output=True,
    )
    time.sleep(2)

    logger.info(f"Открываю Chrome с вашим обычным профилем (порт {port})...")
    subprocess.Popen([chrome_exe, f"--remote-debugging-port={port}"])
    time.sleep(3)


def connect_to_existing_chrome(p, cfg: dict, logger):
    """Подключается к Chrome через CDP. Возвращает (browser, context, page).
    Ничего не закрывает по завершении работы - это ваш настоящий браузер."""
    port = cfg.get("cdp_port", 9222)
    url = f"http://localhost:{port}"

    last_error = None
    for attempt in range(3):
        try:
            browser = p.chromium.connect_over_cdp(url)
            context = browser.contexts[0] if browser.contexts else browser.new_context()
            page = context.new_page()
            return browser, context, page
        except Exception as e:
            last_error = e
            if attempt == 0:
                # Похоже, Chrome ещё не запущен с нужным флагом - запускаем.
                ensure_chrome_with_debug_port(port, logger)
            else:
                time.sleep(2)

    raise RuntimeError(
        f"Не удалось подключиться к Chrome через порт {port}: {last_error}"
    )


def _map_samesite(value) -> str:
    """Приводит значение sameSite из разных форматов экспортёров cookie
    к формату, который понимает Playwright."""
    if value is None:
        return "Lax"
    v = str(value).lower()
    if v in ("no_restriction", "none"):
        return "None"
    if v in ("strict",):
        return "Strict"
    return "Lax"


def import_cookies_if_available(context, cfg: dict, profile_dir: Path, logger) -> bool:
    """Если рядом со скриптом лежит cookies.json (экспортированный из
    вашего обычного, уже залогиненного браузера, например расширением
    Cookie-Editor) - подставляет эти cookies в профиль автоматизации.

    Так вход через Google происходит один раз, ВРУЧНУЮ, в вашем обычном
    браузере - автоматизация просто получает уже готовую легитимную
    сессию, без единой попытки самой пройти форму логина Google.

    Возвращает True, если cookies были только что импортированы."""
    cookies_file = str(cfg.get("cookies_import_file", "")).strip()
    if not cookies_file:
        return False

    cookies_path = BASE_DIR / cookies_file
    marker = profile_dir / ".cookies_imported"

    if not cookies_path.exists():
        return False
    if marker.exists():
        return False  # уже импортировали раньше, повторно не нужно

    logger.info(f"Нашёл {cookies_file}, импортирую сессию (cookies)...")
    with open(cookies_path, "r", encoding="utf-8") as f:
        raw_cookies = json.load(f)

    playwright_cookies = []
    for c in raw_cookies:
        try:
            cookie = {
                "name": c["name"],
                "value": c["value"],
                "domain": c.get("domain"),
                "path": c.get("path", "/"),
                "httpOnly": bool(c.get("httpOnly", False)),
                "secure": bool(c.get("secure", False)),
                "sameSite": _map_samesite(c.get("sameSite")),
            }
            expires = c.get("expirationDate") or c.get("expires")
            if expires:
                cookie["expires"] = float(expires)
            playwright_cookies.append(cookie)
        except KeyError:
            continue

    if not playwright_cookies:
        return False

    context.add_cookies(playwright_cookies)
    logger.info(f"Импортировано {len(playwright_cookies)} cookies.")

    profile_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(datetime.now().isoformat(), encoding="utf-8")
    return True


def run_automation_session():
    cfg = load_config()

    images_dir = BASE_DIR / cfg["images_dir"]
    prompts_dir = BASE_DIR / cfg["prompts_dir"]
    videos_dir = BASE_DIR / cfg["output_dir"]
    done_dir = BASE_DIR / cfg["done_dir"]
    failed_dir = BASE_DIR / cfg["failed_dir"]
    logs_dir = BASE_DIR / cfg["logs_dir"]
    profile_dir = BASE_DIR / cfg["profile_dir"]
    pending_downloads_dir = BASE_DIR / cfg.get(
        "pending_downloads_dir", "pending_downloads"
    )

    for d in (
        images_dir,
        prompts_dir,
        videos_dir,
        done_dir,
        failed_dir,
        logs_dir,
        pending_downloads_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(logs_dir)
    logger.info(f"=== Запуск {datetime.now().isoformat()} ===")

    images = find_images(images_dir)
    if not images:
        logger.info("В папке images/ нет файлов для обработки. Завершение.")
        return

    profile_is_new = not profile_dir.exists()

    success_count = 0
    fail_count = 0
    batch_error: BatchIncompleteError | None = None

    with sync_playwright() as p:
        connection_mode = str(cfg.get("connection_mode", "new_browser")).strip().lower()
        is_existing_chrome = connection_mode == "existing_chrome"

        if is_existing_chrome:
            browser, context, page = connect_to_existing_chrome(p, cfg, logger)
            profile_is_new = False  # ваш обычный Chrome уже залогинен
        else:
            launch_kwargs = {"headless": cfg["headless"], "chromium_sandbox": True}
            channel = resolve_browser_channel(cfg, logger)
            if channel:
                logger.info(f"Запускаю браузер через channel='{channel}'")
                launch_kwargs["channel"] = channel

            try:
                context = p.chromium.launch_persistent_context(
                    str(profile_dir),
                    **launch_kwargs,
                )
            except Exception as e:
                if "channel" in launch_kwargs:
                    logger.error(
                        f"Не удалось запустить браузер через channel='{channel}': {e}. "
                        "Пробую встроенный Chromium вместо него."
                    )
                    launch_kwargs.pop("channel")
                    context = p.chromium.launch_persistent_context(
                        str(profile_dir),
                        **launch_kwargs,
                    )
                else:
                    raise
            page = context.pages[0] if context.pages else context.new_page()
            cookies_imported = import_cookies_if_available(
                context, cfg, profile_dir, logger
            )
            if cookies_imported:
                profile_is_new = False

        logger.info(f"Открываю {cfg['syntx_url']}")
        page.goto(cfg["syntx_url"], wait_until="domcontentloaded")

        if profile_is_new:
            wait_for_login(page, profile_is_new, cfg["syntx_url"], logger)

        total = len(images)
        for idx, image_path in enumerate(images, start=1):
            logger.info(f"[{idx}/{total}] Processing {image_path.name}")

            if video_already_done(image_path, videos_dir, cfg):
                logger.info(
                    f"Видео для {image_path.name} уже существует, пропускаю и перемещаю в done/"
                )
                clear_pending_download(cfg, image_path)
                move_to(image_path, done_dir, logger)
                continue

            pending_result = load_pending_download(cfg, image_path)
            if pending_result is not None:
                pending_label = pending_result.message_id or "ещё не определён"
                logger.info(
                    f"Найдена незавершённая операция data-id={pending_label}; "
                    "сначала восстанавливаю её, новую генерацию пока не запускаю."
                )
                try:
                    if not pending_result.message_id:
                        pending_result = wait_for_generation_result(
                            page,
                            cfg,
                            pending_result.bot_ids_before,
                            logger,
                            image_path=image_path,
                        )
                        pending_label = pending_result.message_id
                    if not pending_result.video_url:
                        pending_result = wait_for_existing_generation_result(
                            page,
                            cfg,
                            pending_result.message_id,
                            logger,
                            image_path=image_path,
                        )
                    video_path = videos_dir / f"{image_path.stem}.mp4"
                    download_ready_video(page, cfg, video_path, pending_result, logger)
                    verify_generated_video_motion(
                        video_path,
                        image_path,
                        cfg,
                        logger,
                    )
                    clear_pending_download(cfg, image_path)
                    move_to(image_path, done_dir, logger)
                    success_count += 1
                    logger.info(f"Pending video downloaded: {video_path}")
                    continue
                except StaticVideoError as error:
                    clear_pending_download(cfg, image_path)
                    archive_static_video(video_path, cfg, logger)
                    logger.warning(
                        f"{image_path.name}: {error}. "
                        "The finished card is static, so the same frame will be generated again."
                    )
                    try:
                        page.reload(wait_until="domcontentloaded", timeout=60_000)
                    except Exception as reload_error:
                        logger.warning(
                            f"Could not refresh after static video detection: {reload_error}"
                        )
                except (GenerationRejectedError, GenerationStuckError) as error:
                    clear_pending_download(cfg, image_path)
                    logger.warning(
                        f"Старая операция data-id={pending_label} точно не завершится: "
                        f"{error}. Теперь можно безопасно запустить этот кадр заново."
                    )
                    try:
                        page.reload(wait_until="domcontentloaded", timeout=60_000)
                    except Exception as reload_error:
                        logger.warning(
                            f"Не удалось обновить страницу после старой операции: {reload_error}"
                        )
                except Exception as error:
                    logger.error(
                        f"{image_path.name}: готовое видео пока не удалось скачать: {error}. "
                        "Перезапускаю сессию и продолжу именно это скачивание."
                    )
                    raise SessionRestartRequiredError(str(error)) from error

            prompt_text = find_prompt(
                image_path, prompts_dir, cfg["default_prompt"], logger
            )
            if prompt_text is None:
                reason = "Нет промпта (ни файла, ни default_prompt)"
                logger.error(f"{image_path.name}: {reason}")
                move_to(image_path, failed_dir, logger)
                fail_count += 1
                continue

            logger.info(
                f"Промпт: {prompt_text[:80]}{'...' if len(prompt_text) > 80 else ''}"
            )

            last_error = None
            done = False
            prompt_attempts = build_prompt_attempts(cfg, image_path, prompt_text)
            total_attempts = len(prompt_attempts)

            for attempt, (prompt_kind, active_prompt_text) in enumerate(
                prompt_attempts, start=1
            ):
                if done:
                    break
                try:
                    if attempt > 1:
                        wait_between_actions(
                            cfg, float(cfg.get("retry_delay_multiplier", 2.0))
                        )
                        logger.info(
                            f"Попытка {attempt}/{total_attempts}, режим {prompt_kind}, обновляю страницу..."
                        )
                        page.reload(wait_until="domcontentloaded")
                        wait_between_actions(
                            cfg, float(cfg.get("reload_delay_multiplier", 2.0))
                        )
                    else:
                        logger.info(
                            f"Попытка {attempt}/{total_attempts}, режим {prompt_kind}"
                        )

                    logger.info(
                        f"Текст попытки ({prompt_kind}): {active_prompt_text[:80]}{'...' if len(active_prompt_text) > 80 else ''}"
                    )
                    video_path = process_image(
                        page, cfg, image_path, active_prompt_text, logger
                    )
                    verify_generated_video_motion(
                        video_path,
                        image_path,
                        cfg,
                        logger,
                    )
                    logger.info(f"Video downloaded: {video_path}")
                    move_to(image_path, done_dir, logger)
                    success_count += 1
                    logger.info("Done.")
                    done = True

                except StaticVideoError as e:
                    last_error = f"Runway returned an effectively static video: {e}"
                    logger.warning(f"{image_path.name}: {last_error}")
                    clear_pending_download(cfg, image_path)
                    archive_static_video(
                        videos_dir / f"{image_path.stem}.mp4",
                        cfg,
                        logger,
                    )
                except GenerationRejectedError as e:
                    last_error = f"Сайт отклонил текущую генерацию: {e}"
                    logger.error(f"{image_path.name}: {last_error}")
                except GenerationStuckError as e:
                    last_error = f"SYNTX не запустил текущую задачу: {e}"
                    logger.error(f"{image_path.name}: {last_error}")
                    logger.error(
                        "Stopping this Syntx batch immediately. The current image stays "
                        "queued and will be resumed without being marked successful."
                    )
                    batch_error = BatchIncompleteError(last_error)
                    break
                except DownloadPendingError as e:
                    last_error = str(e)
                    logger.error(f"{image_path.name}: {last_error}")
                    logger.error(
                        "Перезапускаю браузерную сессию; следующий запуск продолжит скачивание, а не генерацию."
                    )
                    raise SessionRestartRequiredError(last_error) from e
                except PreparationFailedError as e:
                    last_error = str(e)
                    logger.error(f"{image_path.name}: {last_error}")
                    raise SessionRestartRequiredError(last_error) from e
                except (PWTimeout, TimeoutError) as e:
                    last_error = f"Таймаут браузерной сессии: {e}"
                    logger.error(f"{image_path.name}: {last_error}")
                    logger.error(
                        "Перезапускаю сессию и восстановлю точную карточку из журнала состояния."
                    )
                    raise SessionRestartRequiredError(last_error) from e
                except Exception as e:
                    last_error = f"Ошибка: {e}"
                    logger.error(f"{image_path.name}: {last_error}")
                    logger.error(
                        "Не теряю файлы состояния: перезапускаю браузерную сессию."
                    )
                    raise SessionRestartRequiredError(last_error) from e

            if batch_error is not None:
                break

            if not done:
                logger.error(
                    f"{image_path.name}: все {total_attempts} допустимые варианты завершились отказом или пустой задачей. "
                    f"Причина: {last_error}"
                )
                move_to(image_path, failed_dir, logger)
                fail_count += 1

        logger.info(
            f"=== завершено. Успешно: {success_count}, с ошибками: {fail_count} ==="
        )
        if cfg.get("keep_browser_open_after_run", True) and not cfg.get(
            "headless", False
        ):
            logger.info(
                "Очередь завершена. Браузер останется открытым до нажатия Enter в этом окне."
            )
            try:
                input(">>> Нажмите Enter, когда захотите закрыть браузер...")
            except EOFError:
                pass

        if is_existing_chrome:
            # Это ваш настоящий браузер - закрываем только вкладку,
            # которую открывали для автоматизации, сам Chrome не трогаем.
            try:
                page.close()
            except Exception:
                pass
        else:
            context.close()

    if batch_error is not None:
        raise batch_error
    if fail_count:
        raise BatchIncompleteError(
            f"Syntx batch finished with {fail_count} failed input(s)"
        )


def main():
    cfg = load_config()
    restart_forever = bool(cfg.get("browser_restart_forever", True))
    max_restarts = max(0, int(cfg.get("browser_restart_attempts", 20)))
    restart_delay = float(cfg.get("browser_restart_delay_seconds", 15))
    restart_count = 0

    while True:
        try:
            run_automation_session()
            return
        except KeyboardInterrupt:
            print("Остановлено пользователем.")
            return
        except BatchIncompleteError:
            raise
        except Exception as error:
            restart_count += 1
            logger = logging.getLogger("syntx")
            message = (
                f"Браузерная сессия завершилась с ошибкой: {error}. "
                f"Перезапуск #{restart_count} через {restart_delay:.0f} сек; "
                "состояние генерации сохранено."
            )
            if logger.handlers:
                logger.exception(message)
            else:
                print(message)

            if not restart_forever and restart_count > max_restarts:
                raise
            time.sleep(restart_delay)


if __name__ == "__main__":
    main()
