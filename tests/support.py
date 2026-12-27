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
"""Helpers that let the app's logic run without a window, a GPU, or a server."""

import contextlib
import re
import sys
import threading
import types
from pathlib import Path

import numpy as np
import soundfile as sf

import gi
gi.require_version('Gtk', '4.0')
from gi.repository import Gtk

import interface

ROOT = Path(__file__).resolve().parents[1]

GRADIO_URL = "http://localhost:7860/"
CPP_URLS = ("http://127.0.0.1:8080/", "http://127.0.0.1:7777/")
LLAMA_URL = "http://127.0.0.1:9931"
LLAMA_MODELS_URL = LLAMA_URL + "/v1/models"
LLAMA_CHAT_URL = LLAMA_URL + "/v1/chat/completions"
NO_SERVER = "No caption servers found."

# A text-only model first, so tests prove the audio one is picked by modality.
LLAMA_MODELS = [
    {"id": "text-only", "architecture": {"input_modalities": ["text"]}},
    {"id": "audio-model", "architecture": {"input_modalities": ["text", "audio"]}},
]


class FakeResponse:
    def __init__(self, text="", payload=None):
        self.text = text
        self._payload = payload

    def json(self):
        return self._payload


class FakeRequests:
    """Stands in for the requests module and records every probe and post."""

    def __init__(self, dead=(), gradio=False, llama=False, llama_models=None, transcript="  hello there  "):
        self.dead = set(dead)
        self.gradio = gradio
        self.llama = llama
        self.llama_models = LLAMA_MODELS if llama_models is None else llama_models
        self.transcript = transcript
        self.gets = []
        self.posts = []

    def get(self, url, timeout=None):
        self.gets.append(url)
        if url in self.dead:
            raise ConnectionError(url)
        if url == LLAMA_MODELS_URL:
            if not self.llama:
                raise ConnectionError(url)
            return FakeResponse(payload={"data": self.llama_models})
        body = "Gradio interface" if (self.gradio and url == GRADIO_URL) else "whisper-server"
        return FakeResponse(body)

    def post(self, url, files=None, data=None, json=None, timeout=None):
        self.posts.append((url, files, data, json))
        if url == LLAMA_CHAT_URL:
            return FakeResponse(payload={"choices": [{"message": {"content": self.transcript}}]})
        return FakeResponse(payload={"text": self.transcript})


class RecordingClient:
    """Stands in for gradio_client.Client."""

    def __init__(self, url, sink, transcript):
        self.url = url
        self.transcript = transcript
        self.predictions = []
        sink.append(self)

    def predict(self, *args, **kwargs):
        self.predictions.append((args, kwargs))
        return [self.transcript]


def wire_requests(monkeypatch, module, dead=(), gradio=False, llama=False, llama_models=None, transcript="  hello there  "):
    """Point a loaded entry module at fakes; returns (fake_requests, clients)."""
    fake = FakeRequests(dead=dead, gradio=gradio, llama=llama, llama_models=llama_models, transcript=transcript)
    clients = []
    monkeypatch.setattr(module.requests, "get", fake.get)
    monkeypatch.setattr(module.requests, "post", fake.post)
    monkeypatch.setattr(module, "Client", lambda url: RecordingClient(url, clients, transcript))
    return fake, clients


class FakeEntry:
    def __init__(self, text=""):
        self._text = text

    def get_text(self):
        return self._text

    def set_text(self, text):
        self._text = text


class FakeCaptionsBox:
    def __init__(self):
        self.text = ""
        self.classes = []
        self.history = []

    def set_text(self, text):
        self.text = text
        self.history.append(text)

    def set_css_classes(self, classes):
        self.classes = list(classes)


class FakeDialog:
    def __init__(self):
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class FakeWindow:
    """A cpWindow stand-in with no GTK widget behind it.

    MainWindow's methods only read plain attributes, so the real ones can be
    handed this object. show_caption delegates to the real method rather than
    being copied here, so a change there still shows up as a failure.
    """

    def __init__(self, name="", text=None, chunks=1):
        self.file_entry = FakeEntry(name)
        self.captions_box = FakeCaptionsBox()
        frames = interface.sample_rate * interface.chunk_time
        self.recording = [np.zeros(frames, dtype=np.float32) for _ in range(chunks)]
        self.text = [] if text is None else [list(row) for row in text]
        self.allow_transcribing = False
        self.stop_event = threading.Event()

    def show_caption(self, text_chunk):
        return interface.MainWindow.show_caption(self, text_chunk)


def write_wav(path, seconds=1.0, samplerate=16000, channels=1):
    """Create a silent wav on disk; the transcribe paths delete what they read."""
    frames = int(seconds * samplerate) * channels
    sf.write(str(path), np.zeros(frames, dtype=np.float32), samplerate=samplerate, format='wav')
    return Path(path)


def load_entry(filename, name=None):
    """Import an entry-point script without opening a window.

    Both entry scripts call app.run(sys.argv) at module level, so that call is
    dropped from the source before it is compiled.
    """
    path = ROOT / filename
    source = re.sub(r"^app\.run\(.*$", "", path.read_text(), flags=re.MULTILINE)
    module = types.ModuleType(name or path.stem)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


@contextlib.contextmanager
def stubbed_modules(**modules):
    """Install fake modules for the duration of the block, then undo it."""
    saved = {name: sys.modules.get(name) for name in modules}
    try:
        sys.modules.update(modules)
        yield
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


def load_jax_entry(transcript="hello there", runtime=0.5):
    """Load caption_anything.py with the whisper-jax loader stubbed out.

    Returns (module, loader); loader.calls records what transcribe() asked for,
    and loader.transcript is what the next call will "transcribe".
    """
    loader = types.ModuleType("tqdm_loader")
    loader.calls = []
    loader.transcript = transcript

    def tqdm_generate(inputs, **kwargs):
        loader.calls.append((inputs, kwargs))
        return loader.transcript, runtime

    loader.tqdm_generate = tqdm_generate
    loader.init_pipeline = lambda: None

    with stubbed_modules(tqdm_loader=loader):
        module = load_entry("caption_anything.py")
    return module, loader