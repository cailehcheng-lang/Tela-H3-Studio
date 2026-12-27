# -*- coding: utf-8 -*-
"""首尾帧 (fl2va) 声音参考：ref_items 里的音频应作为 <Audio 1..N>
以 --ref 形式与 --first-frame / --last-frame 一起下发引擎。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from studio import app as studio_app
from studio import schemas
from tests.test_v055_features import _cfg, _doc, _setup_mock_models

ROOT = Path(__file__).resolve().parents[1]


class TestFl2vaVoiceRef(unittest.TestCase):
    def _plan(self, td: str, **overrides):
        mdir = Path(td) / "models"
        _setup_mock_models(mdir)
        first = Path(td) / "first.jpg"
        last = Path(td) / "last.jpg"
        voice1 = Path(td) / "hero_voice.wav"
        voice2 = Path(td) / "heroine_voice.mp3"
        for p in (first, last):
            p.write_bytes(b"\xff\xd8\xff" + b"\x00" * 64)
        voice1.write_bytes(b"RIFF" + b"\x00" * 64)
        voice2.write_bytes(b"ID3" + b"\x00" * 64)
        req = schemas.VideoGenReq(
            video_submode="fl2va",
            checkpoint="auto",
            lora="none",
            sampler="euler",
            steps=20,
            mp="0.4",
            prompt="<Audio 1> is the voice-timbre reference for (S1). <Audio 2> is the voice-timbre reference for (S2).",
            first_frame=str(first),
            last_frame=str(last),
            ref_items=[str(voice1), str(voice2)],
            **overrides,
        )
        return studio_app.compile_video_plan(req, _cfg(mdir), _doc("0.5.25"), is_preview=True)

    def test_fl2va_emits_first_last_and_audio_refs(self):
        with tempfile.TemporaryDirectory() as td:
            plan = self._plan(td)
            self.assertFalse(plan["has_errors"], plan["conflicts"])
            cmd = plan["cmd"]
            self.assertIn("--first-frame", cmd)
            self.assertIn("--last-frame", cmd)
            ref_vals = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "--ref"]
            self.assertTrue(any("hero_voice.wav" in rv for rv in ref_vals), cmd)
            self.assertTrue(any("heroine_voice.mp3" in rv for rv in ref_vals), cmd)

    def test_fl2va_without_audio_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "models"
            _setup_mock_models(mdir)
            first = Path(td) / "first.jpg"
            first.write_bytes(b"\xff\xd8\xff" + b"\x00" * 64)
            plan = studio_app.compile_video_plan(
                schemas.VideoGenReq(
                    video_submode="fl2va",
                    checkpoint="auto",
                    lora="none",
                    sampler="euler",
                    steps=20,
                    mp="0.4",
                    prompt="A cat waves.",
                    first_frame=str(first),
                ),
                _cfg(mdir),
                _doc("0.5.25"),
                is_preview=True,
            )
            self.assertFalse(plan["has_errors"], plan["conflicts"])
            self.assertNotIn("--ref", plan["cmd"])

    def test_frontend_wires_fl_voice_ref(self):
        media = (ROOT / "studio/static/js/components/media-prompt.js").read_text(encoding="utf-8")
        swap = (ROOT / "studio/static/js/workspaces/video-swap.js").read_text(encoding="utf-8")
        queue = (ROOT / "studio/static/js/workspaces/preflight-queue.js").read_text(encoding="utf-8")
        self.assertIn("vidFlAudio", media)
        self.assertIn("ensureFlVoiceRefBoxes", swap)
        self.assertIn("bVidFlAudioList", swap)
        self.assertIn("vsub === 'fl2va'", queue)


if __name__ == "__main__":
    unittest.main()
