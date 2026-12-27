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
"""Save-path tests: the five files write_file() produces.

These are the outputs other programs consume (subtitle editors, players), so a
change in the timestamp math or in how filenames are built silently breaks the
app's whole purpose. No window, no audio device, no server.
"""

import pytest
import soundfile as sf
from pathlib import Path

from gi.repository import Gtk

import interface
from support import FakeDialog, FakeWindow

# Deliberately awkward times: sub-second fractions, a value over two minutes.
CAPTIONS = [
    [0.0, 2.0, "hello there"],
    [2.04, 4.5, "general kenobi"],
    [125.25, 127.0, "may the force be with you"],
]


def save(name="notes", text=CAPTIONS, chunks=len(CAPTIONS), widget=None, response=Gtk.ResponseType.YES):
    window = FakeWindow(name, text=text, chunks=chunks)
    interface.MainWindow.write_file(window, widget, response)
    return window


def written(extension):
    return sorted(p.name for p in Path('.').glob(f"*{extension}"))


def everything():
    return sorted(p.name for p in Path('.').iterdir())


class TestTranscriptFiles:
    def test_all_five_files_share_one_stem(self):
        save("notes")
        assert everything() == ["notes.srt", "notes.tsv", "notes.txt", "notes.vtt", "notes.wav"]

    def test_txt_is_one_caption_per_line(self):
        save("notes")
        assert open("notes.txt").read() == "hello there\ngeneral kenobi\nmay the force be with you"

    def test_srt_numbers_cues_and_uses_comma_milliseconds(self):
        save("notes")
        expected = (
            "1\n00:00:00,000 --> 00:00:02,000\nhello there\n\n"
            "2\n00:00:02,040 --> 00:00:04,500\ngeneral kenobi\n\n"
            "3\n00:02:05,250 --> 00:02:07,000\nmay the force be with you\n\n"
        )
        assert open("notes.srt").read() == expected

    def test_tsv_has_a_header_and_integer_milliseconds(self):
        save("notes")
        expected = "start\tend\ttext\n0\t2000\thello there\n2040\t4500\tgeneral kenobi\n125250\t127000\tmay the force be with you\n"
        assert open("notes.tsv").read() == expected

    def test_vtt_starts_with_the_webvtt_signature(self):
        """WebVTT timestamps carry minutes:seconds only, no hours field."""
        save("notes")
        expected = (
            "WEBVTT\n\n"
            "00:00.000 --> 00:02.000\nhello there\n\n"
            "00:02.040 --> 00:04.500\ngeneral kenobi\n\n"
            "02:05.250 --> 02:07.000\nmay the force be with you\n\n"
        )
        assert open("notes.vtt").read() == expected

    def test_no_captions_writes_only_the_wav(self):
        """A backend that never answered leaves no captions: skip the transcript files."""
        window = save("notes", text=[])
        assert everything() == ["notes.wav"]
        assert window.allow_transcribing is True


class TestFilenames:
    @pytest.mark.parametrize("typed", ["notes", "notes.wav", "my notes", "v1.2"])
    def test_extension_is_added_once_and_stems_match(self, typed):
        save(typed)
        stem = typed if typed.endswith(".wav") else typed + ".wav"
        assert stem in written(".wav")
        for extension in (".txt", ".srt", ".tsv", ".vtt"):
            assert stem[:-4] + extension in written(extension)

    def test_blank_name_falls_back_to_a_timestamp(self):
        save("")
        assert len(written(".wav")) == 1
        stem = written(".wav")[0][:-4]
        extensions = (".wav", ".txt", ".srt", ".tsv", ".vtt")
        assert everything() == sorted(stem + ext for ext in extensions)


class TestRecording:
    def test_wav_matches_the_tunables(self):
        """Whisper needs 16 kHz mono, which is what sample_rate/channels promise."""
        chunks = 3
        save("notes", chunks=chunks)
        info = sf.info("notes.wav")
        assert info.samplerate == interface.sample_rate == 16000
        assert info.channels == interface.channels == 1
        assert info.frames == chunks * interface.sample_rate * interface.chunk_time

    def test_buffers_cleared_and_transcribing_reenabled(self):
        window = save("notes")
        assert window.recording == []
        assert window.text == []
        assert window.allow_transcribing is True

    def test_declining_the_overwrite_dialog_writes_nothing(self):
        window = save("notes", response=Gtk.ResponseType.NO)
        assert everything() == []
        assert window.allow_transcribing is True
        assert window.text == CAPTIONS

    def test_confirmation_dialog_is_destroyed(self):
        dialog = FakeDialog()
        save("notes", widget=dialog)
        assert dialog.destroyed is True


class TestCaptionState:
    def test_saved_captions_drive_the_caption_box(self):
        window = FakeWindow("notes", text=CAPTIONS)
        window.show_caption("hello there")
        assert window.captions_box.text == "hello there"
        assert window.captions_box.classes == ["trans"]