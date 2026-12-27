#!/usr/bin/env python
##
## Copyright 2024 Henry Kroll <nospam@thenerdshow.com>
##
## This program is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation; either version 2 of the License, or
## (at your option) any later version.
##
## This program is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
## GNU General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with this program; if not, write to the Free Software
## Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
## MA 02110-1301, USA.
##
"""Per-chunk transcription tests for both backends, with neither installed.

Whisper answers silence with filler like "you" and "[BLANK_AUDIO]"; letting that
through puts junk in the caption line and in every saved transcript. The jax
backend is stubbed, so no GPU and no model download are involved.
"""

import pytest

import interface
from support import FakeWindow, load_entry, load_jax_entry, wire_requests, write_wav

GRADIO_DEAD = "http://localhost:7860/"
BLANK = "[BLANK_AUDIO]"


def run_client(tmp_path, monkeypatch, transcript):
    """Run caption_client's whisper-cpp path against a canned server answer."""
    module = load_entry("caption_client.py")
    wire_requests(monkeypatch, module, dead=(GRADIO_DEAD,), transcript=transcript)
    window = FakeWindow()
    module.cpWindow.transcribe(window, str(write_wav(tmp_path / "chunk.wav")), 0.0, 2.0)
    return window


def run_jax(tmp_path, transcript, seconds=None):
    """Run caption_anything's in-process path against a stubbed loader."""
    seconds = interface.chunk_time if seconds is None else seconds
    module, loader = load_jax_entry(transcript=transcript)
    path = write_wav(tmp_path / "chunk.wav", seconds=seconds)
    window = FakeWindow()
    module.cpWindow.transcribe(window, str(path), 0.0, float(seconds))
    return module, loader, window, path


class TestServerBackend:
    @pytest.mark.parametrize("filler", ["you", BLANK])
    def test_silence_produces_no_caption(self, tmp_path, monkeypatch, filler):
        window = run_client(tmp_path, monkeypatch, filler)
        assert window.text == []
        # show_caption never runs, so the box keeps its connection message
        assert window.captions_box.classes == []

    def test_speech_is_kept_and_stripped(self, tmp_path, monkeypatch):
        window = run_client(tmp_path, monkeypatch, "  hello there  ")
        assert window.text == [[0.0, 2.0, "hello there"]]


class TestInProcessBackend:
    def test_speech_is_kept(self, tmp_path):
        _, _, window, _ = run_jax(tmp_path, "hello there")
        assert window.text == [[0.0, 2.0, "hello there"]]
        assert window.captions_box.classes == ["trans"]

    def test_the_you_hallucination_is_dropped(self, tmp_path):
        _, _, window, _ = run_jax(tmp_path, "you")
        assert window.text == []

    def test_the_chunk_file_is_removed(self, tmp_path):
        _, _, _, path = run_jax(tmp_path, "hello there")
        assert not path.exists()

    def test_the_model_gets_the_configured_task_and_chunk(self, tmp_path):
        module, loader, _, _ = run_jax(tmp_path, "hello there")
        inputs, kwargs = loader.calls[0]
        assert kwargs == {"task": module.task, "return_timestamps": module.return_timestamps}
        assert inputs["sampling_rate"] == module.sample_rate
        assert inputs["array"].shape == (module.sample_rate * interface.chunk_time,)


@pytest.mark.xfail(strict=True, reason="caption_anything.py still filters only 'you'")
def test_both_backends_drop_the_same_silence_output(tmp_path):
    """The two entry points must agree on what Whisper says during silence."""
    _, _, window, _ = run_jax(tmp_path, BLANK)
    assert window.text == []