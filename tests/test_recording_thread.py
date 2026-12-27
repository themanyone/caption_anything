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
"""Recording-thread tests: stop handling and silence skipping.

The thread used to loop on `while True` and never observe stop_event, so
Stop/Save left it capturing and transcribing silence forever — audio LLMs
hallucinate captions out of that. These tests drive recording_thread with a
fake microphone and record what it dispatches and what it keeps.
"""

import threading
import types

import numpy as np

import interface


def loud(frames=100, level=0.5):
    return np.full(frames, level, dtype=np.float32)


def silence(frames=100):
    return np.zeros(frames, dtype=np.float32)


class TestChunkIsSilent:
    def test_zeros_are_silent(self):
        assert interface.chunk_is_silent(silence())

    def test_empty_chunk_is_silent(self):
        assert interface.chunk_is_silent(np.zeros(0, dtype=np.float32))

    def test_loud_tone_is_not_silent(self):
        assert not interface.chunk_is_silent(loud())

    def test_room_tone_below_the_threshold_is_silent(self):
        # 0.001 RMS is about -60 dB, well under the -38 dB cut.
        assert interface.chunk_is_silent(loud(level=0.001))

    def test_threshold_is_configurable(self):
        chunk = loud(level=0.05)  # about -26 dB
        assert not interface.chunk_is_silent(chunk, threshold_db=-38)
        assert interface.chunk_is_silent(chunk, threshold_db=-20)


class FakeRecorder:
    """Pops canned chunks; when they run out it calls on_stop and returns silence."""

    def __init__(self, chunks, on_stop=None):
        self.chunks = list(chunks)
        self.on_stop = on_stop
        self.records = 0

    def record(self, numframes):
        self.records += 1
        if self.chunks:
            return self.chunks.pop(0)
        if self.on_stop:
            self.on_stop()
        return silence(numframes)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeMicrophone:
    def __init__(self, recorder):
        self._recorder = recorder

    def recorder(self, **kwargs):
        return self._recorder


class FakeTempFile:
    """Stands in for NamedTemporaryFile without touching the filesystem."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def drive_thread(monkeypatch, tmp_path, chunks):
    """Run recording_thread once; the fake mic stops it after the chunks run out."""
    dispatched = []
    stop_event = threading.Event()
    recorder = FakeRecorder(chunks, stop_event.set)
    window = types.SimpleNamespace(
        input_id="fake-device",
        stop_event=stop_event,
        transcribe=lambda *args: None,
    )

    monkeypatch.setattr(
        interface.sc, "get_microphone",
        lambda device_id, loopback: FakeMicrophone(recorder))
    monkeypatch.setattr(interface.GLib, "idle_add",
                        lambda func, *args: dispatched.append(args) or False)
    monkeypatch.setattr(interface.sf, "write", lambda *args, **kwargs: None)
    counter = iter(range(100))
    monkeypatch.setattr(
        interface.tempfile, "NamedTemporaryFile",
        lambda **kwargs: FakeTempFile(str(tmp_path / f"chunk{next(counter)}.wav")))

    interface.MainWindow.recording_thread(window)
    return window, dispatched, stop_event, recorder


class TestRecordingThread:
    def test_thread_ends_when_stop_event_is_set(self, monkeypatch, tmp_path):
        # Two loud chunks, then the fake mic trips stop_event; the thread must
        # end instead of looping forever on silence.
        window, dispatched, stop_event, recorder = drive_thread(
            monkeypatch, tmp_path, [loud(), loud()])
        assert stop_event.is_set()
        assert len(dispatched) == 2
        assert recorder.records == 3  # one extra read before the loop condition re-checks

    def test_silent_chunks_are_not_dispatched(self, monkeypatch, tmp_path):
        window, dispatched, _, recorder = drive_thread(
            monkeypatch, tmp_path, [loud(), silence(), loud()])
        assert len(dispatched) == 2  # the silent middle chunk was skipped

    def test_silent_chunks_stay_in_the_recording(self, monkeypatch, tmp_path):
        # The saved wav should still reflect everything captured, silence or not.
        window, dispatched, _, _ = drive_thread(
            monkeypatch, tmp_path, [loud(), silence(), loud()])
        assert len(window.recording) == 4

    def test_dispatched_chunks_carry_start_and_end_times(self, monkeypatch, tmp_path):
        _, dispatched, _, _ = drive_thread(monkeypatch, tmp_path, [loud(), loud()])
        for path, start_time, end_time in dispatched:
            assert path.endswith(".wav")
            assert start_time <= end_time