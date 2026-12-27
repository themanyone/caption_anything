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
"""Server-detection tests for caption_client.py, with no server running.

The probe order, the ports, and the request shapes are the contract with
whisper.cpp, Gradio, and llama-server; a change on any side shows up here first.
"""

import base64

import pytest

from support import (
    CPP_URLS,
    GRADIO_URL,
    LLAMA_CHAT_URL,
    LLAMA_MODELS_URL,
    NO_SERVER,
    FakeWindow,
    load_entry,
    wire_requests,
    write_wav,
)


@pytest.fixture
def entry():
    """A fresh copy of caption_client.py, so its cached detection starts empty."""
    return load_entry("caption_client.py")


def transcribe(module, window, path, start=0.0, end=2.0):
    module.cpWindow.transcribe(window, str(path), start, end)
    return window


class TestDetection:
    def test_gradio_wins_when_it_answers(self, entry, monkeypatch, tmp_path):
        _, clients = wire_requests(monkeypatch, entry, gradio=True)
        window = transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        assert entry.client_type == "gradio"
        assert window.captions_box.history[0] == "Connected to Gradio server: " + GRADIO_URL
        assert len(clients) == 1
        assert clients[0].url == GRADIO_URL

    def test_whisper_cpp_takes_8080_before_7777(self, entry, monkeypatch, tmp_path):
        fake, _ = wire_requests(monkeypatch, entry, dead=(GRADIO_URL,))
        transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        assert entry.client_type == "whisper-cpp"
        assert entry.whisper_port == 8080
        # 7777 is never probed once 8080 answers
        assert fake.gets == [GRADIO_URL, CPP_URLS[0]]

    def test_whisper_cpp_falls_through_to_7777(self, entry, monkeypatch, tmp_path):
        fake, _ = wire_requests(monkeypatch, entry, dead=(GRADIO_URL, CPP_URLS[0]))
        transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        assert entry.whisper_port == 7777
        assert fake.gets == [GRADIO_URL, CPP_URLS[0], CPP_URLS[1]]

    def test_all_probes_failing_reports_no_servers(self, entry, monkeypatch, tmp_path):
        # Every probe fails, including llama-server, so this stays hermetic
        # even when a real server happens to be listening on one of them.
        wire_requests(monkeypatch, entry, dead=(GRADIO_URL, *CPP_URLS, LLAMA_MODELS_URL))
        window = FakeWindow()
        transcribe(entry, window, write_wav(tmp_path / "chunk.wav"))
        assert window.captions_box.text == NO_SERVER
        assert window.text == []

    def test_llama_server_is_probed_last(self, entry, monkeypatch, tmp_path):
        fake, _ = wire_requests(monkeypatch, entry,
                                dead=(GRADIO_URL, *CPP_URLS), llama=True)
        transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        assert entry.client_type == "llama-server"
        assert entry.llama_model == "audio-model"
        assert fake.gets == [GRADIO_URL, *CPP_URLS, LLAMA_MODELS_URL]

    def test_whisper_cpp_wins_before_llama_is_probed(self, entry, monkeypatch, tmp_path):
        fake, _ = wire_requests(monkeypatch, entry, dead=(GRADIO_URL,), llama=True)
        transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        assert entry.client_type == "whisper-cpp"
        assert LLAMA_MODELS_URL not in fake.gets

    def test_llama_server_without_audio_model_reports_no_server(self, entry, monkeypatch, tmp_path):
        window = FakeWindow()
        wire_requests(monkeypatch, entry,
                      dead=(GRADIO_URL, *CPP_URLS),
                      llama=True,
                      llama_models=[{"id": "text-only",
                                    "architecture": {"input_modalities": ["text"]}}])
        transcribe(entry, window, write_wav(tmp_path / "chunk.wav"))
        assert window.captions_box.text == NO_SERVER
        assert window.text == []

    def test_detection_happens_once_and_is_reused(self, entry, monkeypatch, tmp_path):
        fake, _ = wire_requests(monkeypatch, entry, dead=(GRADIO_URL,))
        window = FakeWindow()
        transcribe(entry, window, write_wav(tmp_path / "one.wav"), 0.0, 2.0)
        probes = len(fake.gets)
        transcribe(entry, window, write_wav(tmp_path / "two.wav"), 2.0, 4.0)
        assert len(fake.gets) == probes
        assert len(fake.posts) == 2
        assert window.text == [[0.0, 2.0, "hello there"], [2.0, 4.0, "hello there"]]


class TestInferenceContract:
    def test_whisper_cpp_posts_the_expected_fields(self, entry, monkeypatch, tmp_path):
        fake, _ = wire_requests(monkeypatch, entry, dead=(GRADIO_URL,))
        transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        url, files, data, _json = fake.posts[0]
        assert url == "http://127.0.0.1:8080/inference"
        assert sorted(files) == ["file"]
        assert data == {"temperature": "0.2", "response-format": "json"}

    def test_llama_server_posts_audio_with_transcribe_prompt(self, entry, monkeypatch, tmp_path):
        path = write_wav(tmp_path / "chunk.wav")
        expected_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        fake, _ = wire_requests(monkeypatch, entry,
                                dead=(GRADIO_URL, *CPP_URLS), llama=True)
        window = transcribe(entry, FakeWindow(), path)
        url, _files, _data, payload = fake.posts[0]
        assert url == LLAMA_CHAT_URL
        assert payload["model"] == "audio-model"
        assert payload["temperature"] == 0.0
        system, user = payload["messages"]
        assert system["role"] == "system"
        assert "verbatim" in system["content"]
        parts = user["content"]
        assert parts[1] == {"type": "input_audio",
                            "input_audio": {"data": expected_b64, "format": "wav"}}
        assert window.text == [[0.0, 2.0, "hello there"]]

    def test_gradio_predicts_the_named_api(self, entry, monkeypatch, tmp_path):
        _, clients = wire_requests(monkeypatch, entry, gradio=True)
        transcribe(entry, FakeWindow(), write_wav(tmp_path / "chunk.wav"))
        args, kwargs = clients[0].predictions[0]
        assert args[1:] == ("transcribe", False)
        assert kwargs == {"api_name": "/predict_1"}

    def test_caption_is_stripped_and_timed(self, entry, monkeypatch, tmp_path):
        wire_requests(monkeypatch, entry, dead=(GRADIO_URL,))
        window = FakeWindow()
        transcribe(entry, window, write_wav(tmp_path / "chunk.wav"), 4.0, 6.0)
        assert window.text == [[4.0, 6.0, "hello there"]]
        assert window.captions_box.classes == ["trans"]

    @pytest.mark.parametrize("gradio", [False, True], ids=["whisper-cpp", "gradio"])
    def test_temporary_chunk_is_removed(self, entry, monkeypatch, tmp_path, gradio):
        wire_requests(
            monkeypatch,
            entry,
            dead=(GRADIO_URL,) if not gradio else (),
            gradio=gradio,
        )
        path = write_wav(tmp_path / "chunk.wav")
        transcribe(entry, FakeWindow(), path)
        assert not path.exists()

    def test_llama_temporary_chunk_is_removed(self, entry, monkeypatch, tmp_path):
        wire_requests(monkeypatch, entry,
                      dead=(GRADIO_URL, *CPP_URLS), llama=True)
        path = write_wav(tmp_path / "chunk.wav")
        transcribe(entry, FakeWindow(), path)
        assert not path.exists()