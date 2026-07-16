from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from playwright.sync_api import BrowserContext, Locator, Page, TimeoutError, sync_playwright

from .config import PipelineConfig
from .directing import style_profile
from .images import save_normalized_image, validate_generated_image
from .state import ProjectStore, utc_now

EDITOR_SELECTORS = (
    "rich-textarea div[contenteditable='true']",
    "div.ql-editor[contenteditable='true']",
    "div[role='textbox'][contenteditable='true']",
    "textarea[aria-label*='prompt' i]",
    "textarea",
)

RESPONSE_SELECTORS = (
    "model-response",
    "[data-test-id='model-response']",
    "message-content",
    "response-element",
    "generated-image",
    ".model-response-text",
    "[class*='response-container']",
)

GENERATED_IMAGE_SELECTOR = "generated-image"
IMAGE_TOOL_SELECTED_SELECTOR = (
    "input-area-v2 button:has(mat-icon[data-mat-icon-name='image_create'])"
)
IMAGE_TOOL_TRIGGER_SELECTORS = (
    "input-area-v2 gem-icon-button:has(mat-icon[data-mat-icon-name='plus'])",
    "input-area-v2 button:has(mat-icon[data-mat-icon-name='plus'])",
    "gem-icon-button:has(mat-icon[data-mat-icon-name='plus'])",
    "button:has(mat-icon[data-mat-icon-name='plus'])",
)
IMAGE_TOOL_ITEM_SELECTOR = (
    "button[role='menuitemcheckbox']:has(mat-icon[data-mat-icon-name='image_create']), "
    "button:has(mat-icon[data-mat-icon-name='image_create'])"
)
DOWNLOAD_BUTTON_SELECTORS = (
    "[data-test-id='download-generated-image-button']",
    "gem-icon-button[aria-label*='Download image' i]",
    "gem-icon-button[aria-label*='Скачать изображение' i]",
    "button[aria-label*='Download image' i]",
    "button[aria-label*='Скачать изображение' i]",
)
STOP_GENERATION_SELECTORS = (
    "input-area-v2 button[data-test-id='stop-response-button']",
    "input-area-v2 button[data-test-id='stop-button']",
    "input-area-v2 button[data-test-id*='stop' i]",
    "input-area-v2 gem-icon-button[data-test-id*='stop' i]",
    "input-area-v2 button[aria-label*='Stop response' i]",
    "input-area-v2 button[aria-label*='Stop generating' i]",
    "input-area-v2 button[aria-label*='Stop' i]",
    "input-area-v2 button[aria-label*='Остановить ответ' i]",
    "input-area-v2 button[aria-label*='Остановить генерацию' i]",
    "input-area-v2 button[aria-label*='Останов' i]",
    "input-area-v2 gem-icon-button[aria-label*='Stop' i]",
    "input-area-v2 gem-icon-button[aria-label*='Останов' i]",
    "input-area-v2 button:has(mat-icon[data-mat-icon-name='stop'])",
    "input-area-v2 button:has(mat-icon[data-mat-icon-name='stop_circle'])",
    "input-area-v2 button:has(mat-icon[fonticon='stop'])",
    "input-area-v2 button:has(mat-icon[fonticon='stop_circle'])",
)
DOWNLOAD_MENU_SELECTOR = (
    "[role='menuitem']:has(mat-icon[data-mat-icon-name='download']), "
    "[role='menuitemcheckbox']:has(mat-icon[data-mat-icon-name='download']), "
    "button:has(mat-icon[data-mat-icon-name='download'])"
)

ERROR_PHRASES = (
    "something went wrong",
    "unable to generate",
    "couldn't generate",
    "cannot generate",
    "failed to generate",
    "generation failed",
    "try again",
    "произошла ошибка",
    "не удалось создать",
    "не удалось сгенерировать",
    "ошибка генерации",
)

REGION_BLOCK_PHRASES = (
    "gemini isn't currently supported in your country",
    "gemini is not currently supported in your country",
    "gemini пока не поддерживается в вашей стране",
)

GEMINI_PROFILE_LOCK = threading.Lock()
GEMINI_LOGIN_ACTIVE = threading.Event()
READY_MARKER_VERSION = "gemini-session-v2"
GOOGLE_AUTH_COOKIES = {
    "SID",
    "HSID",
    "SSID",
    "APISID",
    "SAPISID",
    "__Secure-1PSID",
    "__Secure-3PSID",
}


class GeminiRegionBlocked(RuntimeError):
    pass


class GeminiGenerationError(RuntimeError):
    pass


def _is_specific_chat_url(url: str) -> bool:
    return bool(re.search(r"https://gemini\.google\.com/app/[a-z0-9_-]+", url, re.IGNORECASE))


def _prompt_fingerprint(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _normalized_editor_text(value: str) -> str:
    return value.replace("\u00a0", " ").replace("\r\n", "\n").strip()


def _ready_marker(config: PipelineConfig) -> Path:
    return config.path("gemini_profile_dir", "browser_profiles/gemini") / ".gemini-ready"


def _ready_marker_value(config: PipelineConfig) -> str:
    channel = str(config.get("gemini_browser_channel", "msedge")).strip().lower()
    return f"{READY_MARKER_VERSION}:{channel}"


def gemini_profile_ready(config: PipelineConfig) -> bool:
    try:
        return _ready_marker(config).read_text(encoding="ascii").strip() == _ready_marker_value(config)
    except (FileNotFoundError, OSError, UnicodeError):
        return False


def _mark_gemini_profile_ready(config: PipelineConfig) -> None:
    marker = _ready_marker(config)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(_ready_marker_value(config), encoding="ascii")


def _invalidate_gemini_profile(config: PipelineConfig) -> None:
    _ready_marker(config).unlink(missing_ok=True)


def _has_google_session(context: BrowserContext) -> bool:
    try:
        cookies = context.cookies(["https://accounts.google.com", "https://gemini.google.com"])
    except Exception:
        return False
    return any(cookie.get("name") in GOOGLE_AUTH_COOKIES for cookie in cookies)


def _editor_is_visible(page: Page, timeout: int = 400) -> bool:
    for selector in EDITOR_SELECTORS:
        try:
            if page.locator(selector).last.is_visible(timeout=timeout):
                return True
        except Exception:
            continue
    return False


class GeminiImageGenerator:
    def __init__(
        self,
        config: PipelineConfig,
        store: ProjectStore,
        project_id: str,
        logger: Callable[[str], None],
    ) -> None:
        self.config = config
        self.store = store
        self.project_id = project_id
        self.paths = store.paths(project_id)
        self.logger = logger

    def generate_all(self, stop: Callable[[], None]) -> None:
        state = self.store.load(self.project_id)
        scenes = state.get("scenes", [])
        output_dir = self.paths.directory("gemini_raw")
        total = len(scenes)
        if not scenes:
            raise RuntimeError("Storyboard is empty")
        if GEMINI_LOGIN_ACTIVE.is_set():
            raise RuntimeError("Gemini sign-in is still open. Finish sign-in and close Edge first")
        if not gemini_profile_ready(self.config):
            raise RuntimeError("Gemini account is not verified. Use the Gemini button before starting")
        while not GEMINI_PROFILE_LOCK.acquire(timeout=1):
            stop()
        try:
            with sync_playwright() as playwright:
                context = self._launch_context(playwright)
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    chat_url = state.get("artifacts", {}).get("gemini_chat_url")
                    self._open_chat(
                        page,
                        str(chat_url or self.config.get("gemini_url")),
                        stop,
                    )
                    if not _has_google_session(context):
                        _invalidate_gemini_profile(self.config)
                        raise RuntimeError("Gemini session expired. Sign in again with the Gemini button")
                    _mark_gemini_profile_ready(self.config)
                    self._ensure_model(page)
                    self._generate_scenes(page, state, scenes, output_dir, total, stop)
                except Exception:
                    screenshot = self.paths.directory("logs") / "gemini-error.png"
                    try:
                        page.screenshot(path=str(screenshot), full_page=True)
                    except Exception:
                        pass
                    raise
                finally:
                    context.close()
        finally:
            GEMINI_PROFILE_LOCK.release()

    def _generate_scenes(
        self,
        page: Page,
        state: dict[str, Any],
        scenes: list[dict[str, Any]],
        output_dir: Path,
        total: int,
        stop: Callable[[], None],
    ) -> None:
        completed = 0
        aspect_ratio = str(state.get("settings", {}).get("aspect_ratio", "16:9"))
        self.store.set_stage(
            self.project_id,
            "images",
            "running",
            "Проверяю уже скачанные изображения",
            completed,
            total,
        )
        for scene in scenes:
            stop()
            target = output_dir / f"{state['prefix']}-{int(scene['index']):03d}.png"
            if validate_generated_image(target, aspect_ratio):
                completed += 1
                self._mark_scene_completed(scene, target, page.url)
                self.store.set_stage(
                    self.project_id,
                    "images",
                    "running",
                    f"Найдено готовых изображений: {completed} из {total}",
                    completed,
                    total,
                )
                continue
            target.unlink(missing_ok=True)
            prompt = self._scene_prompt(state, scene, int(scene["index"]) == 1)
            self.logger(f"Gemini: creating {target.stem}")
            self.store.set_stage(
                self.project_id,
                "images",
                "running",
                f"Gemini: создаю {target.stem}",
                completed,
                total,
            )
            try:
                self._generate_one(page, state, scene, prompt, target, stop)
            except Exception:
                stop()
                self._persist_scene(
                    scene,
                    {"image_status": "failed", "gemini_status": "failed"},
                    page.url,
                )
                raise
            completed += 1
            self._mark_scene_completed(scene, target, page.url)
            self.store.set_stage(
                self.project_id,
                "images",
                "running",
                f"Скачано и проверено {completed} из {total} изображений",
                completed,
                total,
            )

    def _launch_context(self, playwright: Any) -> BrowserContext:
        profile = self.config.path("gemini_profile_dir", "browser_profiles/gemini")
        profile.mkdir(parents=True, exist_ok=True)
        return playwright.chromium.launch_persistent_context(
            str(profile),
            channel=self.config.get("gemini_browser_channel", "chrome"),
            headless=bool(self.config.get("gemini_headless", False)),
            accept_downloads=True,
            downloads_path=str(self.paths.directory("downloads/gemini")),
            viewport={"width": 1440, "height": 1000},
            locale="ru-RU",
            chromium_sandbox=True,
        )

    def _ensure_model(self, page: Page) -> None:
        desired = str(self.config.get("gemini_model", "Pro")).strip()
        if not desired:
            return
        model_names = {"fast", "flash", "flash-lite", "pro", "thinking"}
        picker: Locator | None = None
        direct_picker = page.locator("button[data-test-id='bard-mode-menu-button']").last
        try:
            if direct_picker.is_visible(timeout=2_000):
                picker = direct_picker
        except Exception:
            pass
        buttons = page.locator("button")
        for index in range(buttons.count()):
            button = buttons.nth(index)
            try:
                if not button.is_visible():
                    continue
                text = " ".join(button.inner_text(timeout=500).split()).lower()
                aria = (button.get_attribute("aria-label") or "").lower()
                if text == desired.lower():
                    self.logger(f"Gemini model is already {desired}")
                    return
                if picker is None and (text in model_names or "model" in aria or "модел" in aria):
                    picker = button
            except Exception:
                continue
        if picker is None:
            self.logger("Gemini model picker was not found; keeping the current model")
            return
        try:
            picker.click()
            options = page.locator("[role='option'], [role='menuitem'], button")
            exact = re.compile(rf"^\s*{re.escape(desired)}\s*$", re.IGNORECASE)
            for index in range(options.count()):
                option = options.nth(index)
                if option == picker:
                    continue
                if option.is_visible() and exact.match(option.inner_text(timeout=500)):
                    option.click()
                    self.logger(f"Gemini model selected: {desired}")
                    return
        except Exception as error:
            self.logger(f"Could not switch Gemini to {desired}; keeping current model: {error}")

    def _open_chat(
        self,
        page: Page,
        url: str,
        stop: Callable[[], None],
    ) -> Locator:
        retry_minutes = max(1, int(self.config.get("gemini_access_retry_minutes", 20)))
        retry_seconds = max(3, int(self.config.get("gemini_access_retry_seconds", 15)))
        deadline = time.monotonic() + retry_minutes * 60
        attempts = 0
        while time.monotonic() < deadline:
            stop()
            attempts += 1
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=60_000)
                return self._wait_for_editor(page, 45, stop)
            except GeminiRegionBlocked:
                state = self.store.load(self.project_id)
                progress = state.get("stages", {}).get("images", {})
                self.store.set_stage(
                    self.project_id,
                    "images",
                    "running",
                    "Gemini недоступен по текущему IP; жду VPN и повторяю вход",
                    int(progress.get("completed", 0)),
                    int(progress.get("total", len(state.get("scenes", [])))),
                )
                self.logger(
                    f"Gemini region is blocked for the current IP; retry {attempts} "
                    f"in {retry_seconds}s"
                )
                self._interruptible_sleep(retry_seconds, stop)
        raise GeminiRegionBlocked(
            "Gemini remains unavailable for the current IP; pending scene was preserved"
        )

    def _reload_same_chat(
        self,
        page: Page,
        scene: dict[str, Any],
        stop: Callable[[], None],
    ) -> None:
        state = self.store.load(self.project_id)
        chat_url = str(
            scene.get("gemini_chat_url")
            or state.get("artifacts", {}).get("gemini_chat_url")
            or page.url
        )
        if not _is_specific_chat_url(chat_url):
            chat_url = str(self.config.get("gemini_url"))
        self.logger(f"Gemini: refreshing chat {chat_url}")
        try:
            if self._same_chat(page.url, chat_url):
                page.reload(wait_until="domcontentloaded", timeout=60_000)
                self._wait_for_editor(page, 45, stop)
            else:
                self._open_chat(page, chat_url, stop)
        except Exception as reload_error:
            self.logger(f"Gemini reload did not recover the editor: {reload_error}")
            self._open_chat(page, chat_url, stop)
        if _is_specific_chat_url(chat_url) and not self._same_chat(page.url, chat_url):
            self._open_chat(page, chat_url, stop)
        self._ensure_model(page)
        self._persist_scene(scene, {"gemini_status": "retrying"}, page.url)

    @staticmethod
    def _same_chat(left: str, right: str) -> bool:
        pattern = r"https://gemini\.google\.com/app/[a-z0-9_-]+"
        left_match = re.search(pattern, left, re.IGNORECASE)
        right_match = re.search(pattern, right, re.IGNORECASE)
        if left_match and right_match:
            return left_match.group(0).casefold() == right_match.group(0).casefold()
        return left.rstrip("/") == right.rstrip("/")

    def _wait_for_editor(
        self,
        page: Page,
        timeout_seconds: int,
        stop: Callable[[], None] | None = None,
    ) -> Locator:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if stop is not None:
                stop()
            if self._region_is_blocked(page):
                raise GeminiRegionBlocked("Gemini is unavailable for the current IP region")
            for selector in EDITOR_SELECTORS:
                locator = page.locator(selector).last
                try:
                    if locator.is_visible(timeout=500):
                        return locator
                except Exception:
                    continue
            time.sleep(1)
        raise RuntimeError("Gemini prompt editor was not found; sign in through the dashboard first")

    @staticmethod
    def _region_is_blocked(page: Page) -> bool:
        try:
            text = page.locator("body").inner_text(timeout=1_000).lower()
        except Exception:
            return False
        return any(phrase in text for phrase in REGION_BLOCK_PHRASES)

    def _scene_prompt(
        self,
        state: dict[str, Any],
        scene: dict[str, Any],
        first_pending: bool,
    ) -> str:
        bible = state.get("visual_bible", {})
        continuity = "; ".join(bible.get("continuity_rules", []))
        people = " | ".join(
            f"{item.get('name')}: {item.get('appearance')}; {item.get('wardrobe')}"
            for item in bible.get("characters", [])
        )
        context = ""
        if first_pending:
            context = (
                "This begins one continuous image sequence. Keep all recurring faces, wardrobe, "
                "architecture, era, palette, and lens language identical in every later image in "
                "this same chat. "
            )
        aspect_ratio = str(state.get("settings", {}).get("aspect_ratio", "16:9"))
        profile = style_profile(state.get("settings", {}).get("style"))
        established_style = str(bible.get("visual_style") or profile["name"])
        return (
            f"Create exactly one new {aspect_ratio} still image in this established visual style: "
            f"{established_style}. Do not answer with prose. "
            f"{context}Continuity rules: {continuity}. Recurring people: {people}. "
            f"Scene {int(scene['index']):03d}: {scene['image_prompt'].strip()}"
        )[:12000]

    def _mark_scene_completed(self, scene: dict[str, Any], target: Path, chat_url: str) -> None:
        self._persist_scene(
            scene,
            {
                "image_status": "completed",
                "gemini_status": "completed",
                "raw_image": str(target.relative_to(self.paths.root)),
            },
            chat_url,
        )

    def _persist_scene(
        self,
        scene: dict[str, Any],
        updates: dict[str, Any],
        chat_url: str = "",
    ) -> None:
        scene.update(updates)
        saved_url = chat_url if _is_specific_chat_url(chat_url) else ""
        if saved_url:
            scene["gemini_chat_url"] = saved_url
        scene_index = int(scene["index"])

        def persist(data: dict[str, Any]) -> None:
            for stored_scene in data.get("scenes", []):
                if int(stored_scene.get("index", -1)) == scene_index:
                    stored_scene.update(updates)
                    if saved_url:
                        stored_scene["gemini_chat_url"] = saved_url
                    break
            if saved_url:
                data.setdefault("artifacts", {})["gemini_chat_url"] = saved_url

        self.store.update(self.project_id, persist)

    def _generate_one(
        self,
        page: Page,
        state: dict[str, Any],
        scene: dict[str, Any],
        prompt: str,
        target: Path,
        stop: Callable[[], None],
    ) -> None:
        attempts = int(self.config.get("gemini_attempts", 4))
        aspect_ratio = str(state.get("settings", {}).get("aspect_ratio", "16:9"))
        prompt_hash = _prompt_fingerprint(prompt)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            stop()
            try:
                if self._recover_pending_image(
                    page,
                    scene,
                    prompt_hash,
                    target,
                    aspect_ratio,
                    stop,
                ):
                    return
                self._ensure_image_mode(page)
                before = self._response_counts(page)
                generated_before = self._generated_image_count(page)
                editor = self._wait_for_editor(page, 60)
                self._type_prompt(page, editor, prompt, stop)
                page.keyboard.press("Enter")
                submitted_url = page.url
                self._persist_scene(
                    scene,
                    {
                        "image_status": "generating",
                        "gemini_status": "submitted",
                        "gemini_prompt_hash": prompt_hash,
                        "gemini_generated_count_before": generated_before,
                        "gemini_submitted_at": utc_now(),
                        "gemini_attempt": attempt,
                    },
                    submitted_url,
                )
                chat_url = self._wait_for_generation_start(
                    page,
                    before,
                    generated_before,
                    submitted_url,
                    stop,
                )
                self._persist_scene(scene, {"gemini_status": "waiting"}, chat_url)
                generated = self._wait_for_generated_image(
                    page,
                    generated_before,
                    stop,
                    int(self.config.get("gemini_timeout_minutes", 4)) * 60,
                )
                self._persist_scene(scene, {"gemini_status": "image_ready"}, page.url)
                try:
                    self._persist_scene(scene, {"gemini_status": "downloading"}, page.url)
                    self._download_and_validate(
                        page,
                        generated,
                        target,
                        aspect_ratio,
                        stop,
                    )
                except Exception as error:
                    self._persist_scene(
                        scene,
                        {
                            "gemini_status": "download_failed",
                            "gemini_last_error": str(error)[-500:],
                        },
                        page.url,
                    )
                    raise
                return
            except GeminiGenerationError as error:
                stop()
                last_error = error
                self._persist_scene(
                    scene,
                    {
                        "gemini_status": "generation_error",
                        "gemini_last_error": str(error)[-500:],
                    },
                    page.url,
                )
                self.logger(
                    f"Gemini generation error on attempt {attempt}/{attempts}; "
                    "refreshing the same chat"
                )
                if attempt < attempts:
                    try:
                        self._reload_same_chat(page, scene, stop)
                    except Exception as recovery_error:
                        last_error = recovery_error
                        self.logger(f"Gemini chat refresh failed: {recovery_error}")
                    self._interruptible_sleep(min(12, 2 * attempt), stop)
            except Exception as error:
                stop()
                last_error = error
                self.logger(f"Gemini attempt {attempt}/{attempts} failed: {error}")
                if attempt < attempts:
                    self._interruptible_sleep(min(30, 4 * attempt), stop)
                    if isinstance(error, TimeoutError):
                        try:
                            self._reload_same_chat(page, scene, stop)
                        except Exception as recovery_error:
                            last_error = recovery_error
                            self.logger(f"Gemini chat refresh failed: {recovery_error}")
                    elif attempt % 2 == 0 and scene.get("gemini_status") != "download_failed":
                        recovery_url = str(scene.get("gemini_chat_url") or page.url)
                        self._open_chat(page, recovery_url, stop)
        self._persist_scene(
            scene,
            {"image_status": "failed", "gemini_status": "failed"},
            page.url,
        )
        raise RuntimeError(f"Gemini failed after {attempts} attempts: {last_error}")

    def _recover_pending_image(
        self,
        page: Page,
        scene: dict[str, Any],
        prompt_hash: str,
        target: Path,
        aspect_ratio: str,
        stop: Callable[[], None],
    ) -> bool:
        recoverable = {"submitted", "waiting", "image_ready", "downloading"}
        if (
            scene.get("gemini_status") not in recoverable
            or scene.get("gemini_prompt_hash") != prompt_hash
        ):
            return False
        chat_url = str(scene.get("gemini_chat_url", ""))
        if not _is_specific_chat_url(chat_url):
            return False
        if page.url != chat_url:
            self._open_chat(page, chat_url, stop)
        generated_before = int(scene.get("gemini_generated_count_before", 0))
        self.logger(f"Gemini: checking submitted scene {int(scene['index']):03d}")
        try:
            generated = self._wait_for_generated_image(
                page,
                generated_before,
                stop,
                int(self.config.get("gemini_recovery_seconds", 20)),
            )
            self._persist_scene(scene, {"gemini_status": "downloading"}, page.url)
            try:
                self._download_and_validate(
                    page,
                    generated,
                    target,
                    aspect_ratio,
                    stop,
                )
            except Exception as error:
                self._persist_scene(
                    scene,
                    {
                        "gemini_status": "download_failed",
                        "gemini_last_error": str(error)[-500:],
                    },
                    page.url,
                )
                self.logger(
                    "Gemini: the finished image could not be downloaded; "
                    "resending the same prompt"
                )
                return False
            self.logger(f"Gemini: recovered {target.stem} without regenerating")
            return True
        except TimeoutError:
            self._stop_generation(page, quiet=True)
            self.logger("Gemini: submitted scene has no finished image; resending prompt")
            self._persist_scene(scene, {"gemini_status": "retrying"}, page.url)
            return False

    def _response_counts(self, page: Page) -> dict[str, int]:
        return {selector: page.locator(selector).count() for selector in RESPONSE_SELECTORS}

    def _wait_for_generation_start(
        self,
        page: Page,
        before: dict[str, int],
        generated_before: int,
        submitted_url: str,
        stop: Callable[[], None],
    ) -> str:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            stop()
            if self._generated_image_count(page) > generated_before:
                return page.url
            for selector in RESPONSE_SELECTORS:
                if page.locator(selector).count() > before.get(selector, 0):
                    return page.url
            if page.url != submitted_url and _is_specific_chat_url(page.url):
                return page.url
            time.sleep(0.5)
        raise TimeoutError("Gemini did not start a new response")

    def _wait_for_generated_image(
        self,
        page: Page,
        generated_before: int,
        stop: Callable[[], None],
        timeout_seconds: int,
    ) -> Locator:
        deadline = time.monotonic() + max(1, timeout_seconds)
        stable_generated: Locator | None = None
        stable_key = ""
        stable_since = 0.0
        while time.monotonic() < deadline:
            stop()
            self._raise_generation_error(page)
            generated_images = page.locator(GENERATED_IMAGE_SELECTOR)
            first_ready: tuple[str, Locator] | None = None
            for index in range(generated_before, generated_images.count()):
                generated = generated_images.nth(index)
                image = generated.locator("img").last
                try:
                    metrics = image.evaluate(
                        "el => ({complete: el.complete, w: el.naturalWidth, h: el.naturalHeight, "
                        "src: el.currentSrc || el.src})"
                    )
                except Exception:
                    continue
                if not metrics.get("complete") or not metrics.get("src"):
                    continue
                if min(int(metrics.get("w", 0)), int(metrics.get("h", 0))) < 512:
                    continue
                key = f"{metrics.get('src', '')}|{metrics.get('w')}x{metrics.get('h')}"
                first_ready = (key, generated)
                break
            if first_ready:
                if first_ready[0] != stable_key:
                    stable_generated = first_ready[1]
                    stable_key = first_ready[0]
                    stable_since = time.monotonic()
                elif (
                    stable_generated is not None
                    and time.monotonic() - stable_since
                    >= max(0.2, int(self.config.get("gemini_image_stable_ms", 500)) / 1000)
                ):
                    self.logger("Gemini: first full-size image is ready; stopping the response")
                    self._stop_generation(page)
                    return stable_generated
            time.sleep(0.25)
        self._stop_generation(page, quiet=True)
        raise TimeoutError("Gemini did not finish a full-size image in time")

    def _stop_generation(self, page: Page, quiet: bool = False) -> bool:
        last_error: Exception | None = None
        for selector in STOP_GENERATION_SELECTORS:
            button = self._last_visible(page.locator(selector))
            if button is None:
                continue
            try:
                button.click(force=True, timeout=5_000)
                if not quiet:
                    self.logger("Gemini: current response stopped after the first image")
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    if self._last_visible(page.locator(selector)) is None:
                        break
                    time.sleep(0.15)
                return True
            except Exception as error:
                last_error = error
        if not quiet and last_error is not None:
            self.logger(f"Gemini stop button could not be clicked: {last_error}")
        return False

    @staticmethod
    def _generated_image_count(page: Page) -> int:
        return page.locator(GENERATED_IMAGE_SELECTOR).count()

    @staticmethod
    def _raise_generation_error(page: Page) -> None:
        responses = page.locator(
            "model-response, [data-test-id='model-response'], message-content"
        )
        if not responses.count():
            return
        try:
            text = responses.last.inner_text(timeout=500).lower()
        except TimeoutError:
            return
        if any(phrase in text for phrase in ERROR_PHRASES):
            raise GeminiGenerationError(text[-500:])

    def _ensure_image_mode(self, page: Page) -> None:
        trigger: Locator | None = None
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            selected = self._last_visible(page.locator(IMAGE_TOOL_SELECTED_SELECTOR))
            if selected is not None:
                return
            for selector in IMAGE_TOOL_TRIGGER_SELECTORS:
                trigger = self._last_visible(page.locator(selector))
                if trigger is not None:
                    break
            if trigger is not None:
                break
            time.sleep(0.25)
        if trigger is None:
            raise RuntimeError("Gemini image-tools button was not found")
        trigger.click()
        deadline = time.monotonic() + 10
        item: Locator | None = None
        while time.monotonic() < deadline:
            item = self._last_visible(page.locator(IMAGE_TOOL_ITEM_SELECTOR))
            if item is not None:
                break
            time.sleep(0.25)
        if item is None:
            raise RuntimeError("Gemini Create images menu item was not found")
        item.click()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            selected = self._last_visible(page.locator(IMAGE_TOOL_SELECTED_SELECTOR))
            if selected is not None:
                self.logger("Gemini Create images mode selected")
                return
            time.sleep(0.25)
        raise RuntimeError("Gemini did not enable Create images mode")

    def _type_prompt(
        self,
        page: Page,
        editor: Locator,
        prompt: str,
        stop: Callable[[], None],
    ) -> None:
        delay = max(0, int(self.config.get("gemini_type_delay_ms", 2)))
        chunk_size = max(40, int(self.config.get("gemini_type_chunk_size", 240)))
        pause_ms = max(0, int(self.config.get("gemini_type_chunk_pause_ms", 25)))
        keyboard_prefix = max(1, int(self.config.get("gemini_keyboard_prefix_chars", 24)))
        for _ in range(2):
            editor.click()
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            prefix = prompt[:keyboard_prefix]
            page.keyboard.type(prefix, delay=delay)
            for offset in range(keyboard_prefix, len(prompt), chunk_size):
                stop()
                page.keyboard.insert_text(prompt[offset : offset + chunk_size])
                if pause_ms:
                    page.wait_for_timeout(pause_ms)
            if _normalized_editor_text(self._editor_text(editor)) == _normalized_editor_text(prompt):
                return
            self.logger("Gemini prompt verification failed; typing it once more")
        raise RuntimeError("Gemini prompt editor did not retain the full prompt")

    @staticmethod
    def _editor_text(editor: Locator) -> str:
        return str(
            editor.evaluate(
                """el => ['INPUT', 'TEXTAREA'].includes(el.tagName)
                    ? el.value
                    : (el.innerText || el.textContent || '')"""
            )
        )

    @staticmethod
    def _last_visible(locator: Locator) -> Locator | None:
        for index in range(locator.count() - 1, -1, -1):
            item = locator.nth(index)
            try:
                if item.is_visible(timeout=500):
                    return item
            except Exception:
                continue
        return None

    @staticmethod
    def _read_image_bytes(image: Locator) -> bytes:
        encoded = image.evaluate(
            """async el => {
                const response = await fetch(el.currentSrc || el.src);
                if (!response.ok) throw new Error(`image fetch ${response.status}`);
                const bytes = new Uint8Array(await response.arrayBuffer());
                let binary = '';
                const chunk = 0x8000;
                for (let i = 0; i < bytes.length; i += chunk) {
                    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
                }
                return btoa(binary);
            }"""
        )
        return base64.b64decode(encoded)

    def _download_and_validate(
        self,
        page: Page,
        generated: Locator,
        target: Path,
        aspect_ratio: str,
        stop: Callable[[], None],
    ) -> None:
        attempts = max(1, int(self.config.get("gemini_download_attempts", 3)))
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            stop()
            target.unlink(missing_ok=True)
            target.with_suffix(".tmp.png").unlink(missing_ok=True)
            try:
                data = self._download_generated_image(page, generated)
                save_normalized_image(data, target)
                if not validate_generated_image(target, aspect_ratio):
                    raise RuntimeError(
                        "downloaded Gemini image failed size, aspect-ratio, or content validation"
                    )
                self.logger(f"Gemini: image downloaded and verified ({attempt}/{attempts})")
                return
            except Exception as error:
                last_error = error
                target.unlink(missing_ok=True)
                target.with_suffix(".tmp.png").unlink(missing_ok=True)
                self.logger(f"Gemini download attempt {attempt}/{attempts} failed: {error}")
                if attempt < attempts:
                    self._interruptible_sleep(
                        max(1, int(self.config.get("gemini_download_retry_seconds", 2))),
                        stop,
                    )
        raise RuntimeError(f"Gemini image download failed after {attempts} attempts: {last_error}")

    def _download_event_bytes(self, download: Any) -> bytes:
        suggested = str(getattr(download, "suggested_filename", "gemini-image.bin"))
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(suggested).name).strip(".-")
        if not safe_name:
            safe_name = "gemini-image.bin"
        temporary = self.paths.directory("downloads/gemini") / (
            f"capture-{time.time_ns()}-{safe_name}"
        )
        try:
            download.save_as(str(temporary))
            data = temporary.read_bytes()
        finally:
            temporary.unlink(missing_ok=True)
        if len(data) < 10_000:
            raise RuntimeError(f"Gemini download is unexpectedly small: {len(data)} bytes")
        return data

    @staticmethod
    def _nearest_visible(locator: Locator, anchor: Locator) -> Locator | None:
        try:
            anchor_box = anchor.bounding_box()
        except Exception:
            anchor_box = None
        best: tuple[float, Locator] | None = None
        for index in range(locator.count()):
            item = locator.nth(index)
            try:
                if not item.is_visible(timeout=500):
                    continue
                box = item.bounding_box()
            except Exception:
                continue
            if not anchor_box or not box:
                return item
            anchor_x = anchor_box["x"] + anchor_box["width"] / 2
            anchor_y = anchor_box["y"] + anchor_box["height"] / 2
            item_x = box["x"] + box["width"] / 2
            item_y = box["y"] + box["height"] / 2
            distance = (anchor_x - item_x) ** 2 + (anchor_y - item_y) ** 2
            if best is None or distance < best[0]:
                best = (distance, item)
        return best[1] if best else None

    def _download_generated_image(self, page: Page, generated: Locator) -> bytes:
        last_error: Exception | None = None
        timeout_ms = max(
            5_000,
            int(self.config.get("gemini_download_timeout_seconds", 20)) * 1000,
        )
        try:
            generated.hover()
        except Exception:
            pass
        roots = [generated]
        try:
            response_root = generated.locator(
                "xpath=ancestor::*[self::model-response or @data-test-id='model-response'][1]"
            )
            if response_root.count():
                roots.append(response_root)
        except Exception:
            pass
        for root in roots:
            for selector in DOWNLOAD_BUTTON_SELECTORS:
                button = self._nearest_visible(root.locator(selector), generated)
                if button is None:
                    continue
                try:
                    with page.expect_download(timeout=timeout_ms) as download_info:
                        button.click(force=True)
                    data = self._download_event_bytes(download_info.value)
                    self.logger("Gemini image downloaded with the full-size button")
                    return data
                except Exception as error:
                    last_error = error

        image = generated.locator("img").last
        try:
            data = self._read_image_bytes(image)
            if len(data) >= 10_000:
                self.logger("Gemini image downloaded from the rendered full-size source")
                return data
        except Exception as error:
            last_error = error

        more: Locator | None = None
        for root in roots:
            more = self._nearest_visible(
                root.locator("[data-test-id='more-menu-button']"),
                generated,
            )
            if more is not None:
                break
        if more is not None:
            try:
                more.click(force=True)
                menu_download = self._last_visible(page.locator(DOWNLOAD_MENU_SELECTOR))
                if menu_download is not None:
                    with page.expect_download(timeout=timeout_ms) as download_info:
                        menu_download.click(force=True)
                    data = self._download_event_bytes(download_info.value)
                    self.logger("Gemini image downloaded through the More menu")
                    return data
            except Exception as error:
                last_error = error
            finally:
                try:
                    page.keyboard.press("Escape")
                except Exception:
                    pass
        raise RuntimeError(f"Gemini image was visible but could not be downloaded: {last_error}")

    @staticmethod
    def _interruptible_sleep(seconds: int, stop: Callable[[], None]) -> None:
        deadline = time.monotonic() + max(0, seconds)
        while time.monotonic() < deadline:
            stop()
            time.sleep(min(0.5, deadline - time.monotonic()))


class GeminiLoginManager:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.status = "idle"
        self.message = ""
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> dict[str, str]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return {"status": self.status, "message": self.message}
            self.status = "opening"
            self.message = "Открываю обычный Microsoft Edge для входа в Gemini"
            self._thread = threading.Thread(target=self._run, daemon=True, name="gemini-login")
            self._thread.start()
        return {"status": self.status, "message": self.message}

    def result(self) -> dict[str, str]:
        with self._lock:
            return {"status": self.status, "message": self.message}

    def _set_status(self, status: str, message: str) -> None:
        with self._lock:
            self.status = status
            self.message = message

    def _run(self) -> None:
        GEMINI_LOGIN_ACTIVE.set()
        try:
            profile = self.config.path("gemini_profile_dir", "browser_profiles/gemini")
            profile.mkdir(parents=True, exist_ok=True)
            previously_ready = gemini_profile_ready(self.config)
            _invalidate_gemini_profile(self.config)

            if previously_ready:
                self._set_status("verifying", "Проверяю сохранённый вход в Gemini")
                try:
                    if self._verify_profile(profile):
                        _mark_gemini_profile_ready(self.config)
                        self._set_status("ready", "Gemini: вход подтверждён, профиль Edge готов")
                        return
                except Exception as error:
                    if not self._profile_is_busy(error):
                        raise

            process = self._open_regular_browser(profile)
            time.sleep(1)
            if process.poll() not in (None, 0):
                raise RuntimeError(f"Microsoft Edge завершился с кодом {process.returncode}")
            self._set_status(
                "waiting",
                "Edge открыт без автоматизации. Войдите в Google, откройте Gemini и закройте окно Edge",
            )
            self._wait_for_login(profile, process)
        except Exception as error:
            _invalidate_gemini_profile(self.config)
            self._set_status("failed", f"Не удалось открыть вход Gemini: {error}")
        finally:
            GEMINI_LOGIN_ACTIVE.clear()

    def _wait_for_login(self, profile: Path, process: subprocess.Popen) -> None:
        timeout_minutes = float(self.config.get("gemini_login_timeout_minutes", 30))
        deadline = time.monotonic() + max(1, timeout_minutes) * 60
        verify_after = time.monotonic() + 4
        while time.monotonic() < deadline:
            if process.poll() is None or time.monotonic() < verify_after:
                time.sleep(1)
                continue
            self._set_status("verifying", "Проверяю вход в Gemini")
            try:
                signed_in = self._verify_profile(profile)
            except Exception as error:
                if self._profile_is_busy(error):
                    self._set_status(
                        "waiting",
                        "Войдите в Google и закройте окно Edge, чтобы завершить проверку",
                    )
                    time.sleep(2)
                    continue
                raise
            if signed_in:
                _mark_gemini_profile_ready(self.config)
                self._set_status("ready", "Gemini: вход подтверждён, профиль Edge готов")
            else:
                _invalidate_gemini_profile(self.config)
                self._set_status(
                    "failed",
                    "Вход не подтверждён. Нажмите Gemini и повторите вход в обычном Edge",
                )
            return
        self._set_status(
            "timeout",
            "Вход не завершён. Закройте окно Edge после входа и нажмите Gemini ещё раз",
        )

    def _verify_profile(self, profile: Path) -> bool:
        with GEMINI_PROFILE_LOCK:
            with sync_playwright() as playwright:
                context = playwright.chromium.launch_persistent_context(
                    str(profile),
                    channel=self.config.get("gemini_browser_channel", "msedge"),
                    headless=True,
                    viewport={"width": 1440, "height": 1000},
                    locale="ru-RU",
                    chromium_sandbox=True,
                )
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    page.goto(
                        self.config.get("gemini_url"),
                        wait_until="domcontentloaded",
                        timeout=30_000,
                    )
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        if _has_google_session(context) and _editor_is_visible(page):
                            return True
                        time.sleep(0.5)
                    return False
                finally:
                    context.close()

    def _open_regular_browser(self, profile: Path) -> subprocess.Popen:
        executable = self._browser_executable()
        command = [
            str(executable),
            "--new-window",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
            f"--user-data-dir={profile.resolve()}",
            str(self.config.get("gemini_url")),
        ]
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        return subprocess.Popen(
            command,
            cwd=str(executable.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=creation_flags,
        )

    def _browser_executable(self) -> Path:
        configured = str(self.config.get("gemini_browser_executable", "")).strip()
        if configured:
            candidate = Path(os.path.expandvars(configured)).expanduser()
            if not candidate.is_absolute():
                candidate = (self.config.base_dir / candidate).resolve()
            if candidate.is_file():
                return candidate
            raise FileNotFoundError(f"Браузер Gemini не найден: {candidate}")

        channel = str(self.config.get("gemini_browser_channel", "msedge")).strip().lower()
        executable_name = "msedge.exe" if channel == "msedge" else "chrome.exe"
        if located := shutil.which(executable_name):
            return Path(located)

        vendor_path = (
            Path("Microsoft/Edge/Application/msedge.exe")
            if channel == "msedge"
            else Path("Google/Chrome/Application/chrome.exe")
        )
        roots = (
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("PROGRAMFILES"),
            os.environ.get("LOCALAPPDATA"),
        )
        for root in roots:
            if root and (candidate := Path(root) / vendor_path).is_file():
                return candidate
        browser_name = "Microsoft Edge" if channel == "msedge" else "Google Chrome"
        raise FileNotFoundError(f"{browser_name} не найден")

    @staticmethod
    def _profile_is_busy(error: Exception) -> bool:
        message = str(error).lower()
        phrases = (
            "processsingleton",
            "user data directory is already in use",
            "profile appears to be in use",
            "opening in existing browser session",
        )
        return any(phrase in message for phrase in phrases)
