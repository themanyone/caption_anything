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
"""Decode-step tests: ffmpeg_read turns each chunk's bytes into model input.

It is a transformers helper that has moved between releases, so a transformers
upgrade can break transcription without any change in this repository. No model,
no GPU, just ffmpeg and a generated wav.
"""

import shutil

import pytest
from transformers.pipelines.audio_utils import ffmpeg_read

import interface
from support import write_wav

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def decode(path, samplerate=interface.sample_rate):
    with open(path, "rb") as handle:
        return ffmpeg_read(handle.read(), samplerate)


@needs_ffmpeg
def test_decode_returns_mono_float32_at_the_model_rate(tmp_path):
    audio = decode(write_wav(tmp_path / "chunk.wav", seconds=1.0))
    assert audio.ndim == 1
    assert audio.dtype.name == "float32"
    assert audio.shape == (interface.sample_rate,)


@needs_ffmpeg
def test_decode_resamples_a_chunk_to_the_model_rate(tmp_path):
    """A device that hands back 22050 Hz still has to reach the model at 16000."""
    path = write_wav(tmp_path / "chunk.wav", seconds=1.0, samplerate=22050)
    assert decode(path).shape == (interface.sample_rate,)


@needs_ffmpeg
def test_a_recorded_chunk_is_exactly_one_chunk_long(tmp_path):
    """The recording loop and the decoder must agree on chunk length."""
    frames = interface.sample_rate * interface.chunk_time
    assert decode(write_wav(tmp_path / "chunk.wav", seconds=interface.chunk_time)).shape == (frames,)