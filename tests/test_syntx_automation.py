from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from playwright.sync_api import sync_playwright

import main as syntx


class ResultTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(headless=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self) -> None:
        self.page = self.browser.new_page()
        self.logger = logging.getLogger(self.id())
        self.cfg = {
            "timeout_minutes": 0.02,
            "poll_interval_seconds": 0.01,
            "error_poll_interval_seconds": 0.01,
            "status_api_enabled": False,
        }

    def tearDown(self) -> None:
        self.page.close()

    @staticmethod
    def _bot_card(message_id: int, body: str) -> str:
        return (
            f'<div class="chat-message" data-is-bot="true" data-id="{message_id}">'
            f'<div class="bot-video-message__content">{body}</div></div>'
        )

    def test_old_error_cards_cannot_hide_a_new_success(self) -> None:
        self.page.set_content(
            self._bot_card(100, '<div class="message-error">old failure</div>')
            + self._bot_card(
                200, '<div class="message-error">another old failure</div>'
            )
        )
        before = syntx.bot_message_ids(self.page)

        self.page.set_content(
            self._bot_card(
                50, '<div class="message-error">newly loaded older failure</div>'
            )
            + self._bot_card(100, '<div class="message-error">old failure</div>')
            + self._bot_card(
                200, '<div class="message-error">another old failure</div>'
            )
            + self._bot_card(
                201,
                '<video><source src="https://cdn.example/generated/current.mp4" type="video/mp4"></video>'
                '<button data-cy="download-file-btn">download</button>',
            )
        )

        result = syntx.wait_for_generation_result(
            self.page, self.cfg, before, self.logger
        )

        self.assertEqual(result.message_id, "201")
        self.assertEqual(result.video_url, "https://cdn.example/generated/current.mp4")

    def test_only_error_inside_current_card_rejects_generation(self) -> None:
        self.page.set_content(
            self._bot_card(300, '<div class="message-error">old failure</div>')
        )
        before = syntx.bot_message_ids(self.page)
        self.page.set_content(
            self._bot_card(300, '<div class="message-error">old failure</div>')
            + self._bot_card(
                301, '<div class="message-error">Video generation failed</div>'
            )
        )

        with self.assertRaises(syntx.GenerationRejectedError):
            syntx.wait_for_generation_result(self.page, self.cfg, before, self.logger)

    def test_visible_download_button_finishes_wait_without_task_id_or_video_src(self) -> None:
        self.page.set_content(self._bot_card(400, "<div>old result</div>"))
        before = syntx.bot_message_ids(self.page)
        self.page.set_content(
            self._bot_card(400, "<div>old result</div>")
            + self._bot_card(
                401,
                '<video></video><button data-cy="download-file-btn">download</button>',
            )
        )

        result = syntx.wait_for_generation_result(
            self.page, self.cfg, before, self.logger
        )

        self.assertEqual(result.message_id, "401")
        self.assertEqual(result.video_url, "")


class DownloadStateTests(unittest.TestCase):
    def test_pending_download_round_trip(self) -> None:
        original_base_dir = syntx.BASE_DIR
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                syntx.BASE_DIR = Path(temp_dir)
                cfg = {"pending_downloads_dir": "pending"}
                image = Path(temp_dir) / "036.png"
                result = syntx.GenerationResult(
                    "246509666", "https://cdn.example/036.mp4"
                )

                record = syntx.save_pending_download(cfg, image, result)

                self.assertTrue(record.exists())
                self.assertEqual(syntx.load_pending_download(cfg, image), result)
                syntx.clear_pending_download(cfg, image)
                self.assertFalse(record.exists())
        finally:
            syntx.BASE_DIR = original_base_dir

    def test_inflight_generation_round_trip_without_video_url(self) -> None:
        original_base_dir = syntx.BASE_DIR
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                syntx.BASE_DIR = Path(temp_dir)
                cfg = {"pending_downloads_dir": "pending"}
                image = Path(temp_dir) / "030.png"
                result = syntx.GenerationResult("246622818")

                record = syntx.save_pending_download(cfg, image, result)

                self.assertTrue(record.exists())
                self.assertEqual(syntx.load_pending_download(cfg, image), result)
        finally:
            syntx.BASE_DIR = original_base_dir

    def test_pre_submit_cursor_survives_browser_restart(self) -> None:
        original_base_dir = syntx.BASE_DIR
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                syntx.BASE_DIR = Path(temp_dir)
                cfg = {"pending_downloads_dir": "pending"}
                image = Path(temp_dir) / "031.png"
                result = syntx.GenerationResult(
                    message_id="", bot_ids_before=("100", "101")
                )

                syntx.save_pending_download(cfg, image, result)

                self.assertEqual(syntx.load_pending_download(cfg, image), result)
        finally:
            syntx.BASE_DIR = original_base_dir

    def test_mp4_signature_is_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video = Path(temp_dir) / "result.mp4"
            video.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"0" * 128)

            syntx.verify_downloaded_video(video, {"min_video_file_size_bytes": 64})

    def test_existing_output_must_be_a_valid_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            videos = Path(temp_dir)
            image = Path(temp_dir) / "029.png"
            output = videos / "029.mp4"
            cfg = {
                "min_video_file_size_bytes": 64,
                "static_video_detection_enabled": False,
            }

            output.write_bytes(b"not a video" * 20)
            self.assertFalse(syntx.video_already_done(image, videos, cfg))

            output.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"0" * 128)
            self.assertTrue(syntx.video_already_done(image, videos, cfg))


class ApiStatusTests(unittest.TestCase):
    @staticmethod
    def _messages(message_id: int, objects: list[dict]) -> dict:
        return {
            "items": [
                {
                    "id": message_id,
                    "created_at": "2026-07-14T19:00:00Z",
                    "message_object": objects,
                }
            ]
        }

    def test_ready_video_url_is_read_from_exact_api_message(self) -> None:
        messages = self._messages(
            246,
            [
                {
                    "object_type": "video",
                    "completed": True,
                    "object_url": "https://cdn.example/246.mp4",
                }
            ],
        )

        status = syntx.parse_generation_api_status(messages, [], "246")

        self.assertEqual(status["status"], "ready")
        self.assertEqual(status["video_url"], "https://cdn.example/246.mp4")

    def test_server_placeholder_without_task_id_stays_identifiable(self) -> None:
        messages = self._messages(
            247,
            [{"object_type": "video", "completed": False, "object_url": ""}],
        )
        inprogress = [
            {
                "message_id": 247,
                "task_id": None,
                "created_at": "2026-07-14T19:00:00Z",
            }
        ]

        status = syntx.parse_generation_api_status(messages, inprogress, "247")

        self.assertEqual(status["status"], "pending")
        self.assertTrue(status["inprogress"])
        self.assertIsNone(status["task_id"])

    def test_explicit_api_error_rejects_only_that_message(self) -> None:
        messages = self._messages(
            248,
            [
                {
                    "object_type": "error",
                    "completed": True,
                    "object_text": "Video generation failed",
                }
            ],
        )

        status = syntx.parse_generation_api_status(messages, [], "248")

        self.assertEqual(status["status"], "rejected")

    def test_watchdog_rejects_placeholder_that_never_received_task_id(self) -> None:
        page = MagicMock()
        page.locator.return_value.count.return_value = 0
        cfg = {
            "error_poll_interval_seconds": 0.01,
            "status_api_poll_seconds": 0,
            "status_api_enabled": True,
            "generation_page_reload_minutes": 60,
            "orphan_without_task_minutes": 0,
            "missing_generation_minutes": 10,
        }
        status = {
            "status": "pending",
            "message_id": "249",
            "task_id": None,
            "inprogress": True,
            "created_at": "2026-07-14T19:00:00Z",
        }

        with patch.object(syntx, "fetch_generation_api_status", return_value=status):
            with self.assertRaises(syntx.GenerationStuckError):
                syntx.wait_for_existing_generation_result(
                    page, cfg, "249", logging.getLogger(self.id())
                )


if __name__ == "__main__":
    unittest.main()
