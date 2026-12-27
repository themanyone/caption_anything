# Caption Anything

<img src="img/ss.png" alt="Caption Anything showing live captions" width="300" align="right">

Live captions for whatever sound is coming out of your computer, or coming in from your
microphone. Offline and private: the audio never leaves your machine when you use the
whisper.cpp server. Great for videos with heavy accents, for hearing or memory loss, for
foreign-language speech, and for glancing at what someone just said on a call instead of
asking them to repeat it.

Captions appear as you speak, and when you stop, the recording and four transcript formats
are saved alongside it.

---

## Quick start

The simplest way to run it is with a `whisper-server` or `llama-server` already listening.

### 1. Start whisper-server

Recommend [whisper.cpp](https://github.com/ggml-org/whisper.cpp) for new installs. Also works with [whisper-jax](https://github.com/sanchit-gandhi/whisper-jax), if that's what you have.

Either start `whisper-server` by hand:

```shell
whisper-server -m models/ggml-small-q4_k.bin --port 7777
```

or, if you already set it up as a user service:

```shell
systemctl --user start whisper
```

Any port works. The client tries Gradio on `7860` first, then whisper.cpp on `8080`, then
`7777`, and uses whichever answers. If none answer, it falls back to a `llama-server` on
`9931` that is serving an audio-capable model, which stands in for whisper.cpp.

### 2. Optional llama.cpp server

If you have [llama.cpp](https://github.com/ggml-org/llama.cpp) and a LLM that supports audio input, such as LFM3-Omni-2B-Q4_0 or Qwen2.5-Omni-7B-IQ4_XS, `caption_client.py` can connect and generate captions with that. This could be handy for those who only want to run one server.

### 3. Install GUI dependencies

GTK 4 bindings are not a pip install, so get them from your package manager first:

```shell
sudo dnf install -y gobject-introspection-devel python3-gobject-devel   # Fedora
sudo apt install -y libgirepository1.0-dev                              # Debian/Ubuntu
```

Then the Python packages:

```shell
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you only want the server path, stop here. `requirements.txt` is everything we need: the GTK bindings, audio capture, and the client that talks to a running
audio transcript server. Nothing heavy is pulled in, so no `jax` install happens. The in-process whisper-jax backend is a separate, optional file:
[optional-jax-requirements.txt](optional-jax-requirements.txt).

### 4. Try it

```shell
python3 caption_client.py
```

You should see **"Connected to whisper.cpp server: http://127.0.0.1:7777"** in the window.
If you instead see *"No Gradio server at localhost:7860 or whisper.cpp server on
localhost:8080/7777, or llama-server on 9931"*, go back to step 1.

Now pick a source and record:

1. In the **From** dropdown, choose a device. Pick something like
   `Monitor of Built-In Analog Stereo` to caption what the computer is playing, or your
   microphone to caption yourself.
2. Optionally type a filename in the header bar.
3. Click **Transcribe**. Captions start appearing every couple of seconds.
4. Click **Stop/Save**.

### 5. See the output

Stopping writes five files into the directory you launched from, using your filename (or
a timestamp if you left it blank):

| File | Contents |
|---|---|
| `.wav` | the full recording |
| `.txt` | captions, one per line |
| `.srt` | subtitles with timestamps |
| `.tsv` | start/end in milliseconds plus text |
| `.vtt` | WebVTT subtitles |

Launch from the project directory so the output lands where you expect, and so the app can
find `style.css`.

---

## Usage tips

**Always on top.** Right-click the title bar and choose *Always on top* to keep captions
visible over other windows.

**Capture both sides of a conversation.** Echo your microphone back to the output so the
monitor device hears everyone:

```shell
gst-launch-1.0 -v autoaudiosrc ! autoaudiosink
```

**WARNING.** This will cause feedback if your volume is too high, and the other party may
hear echoes. Set your levels in your mixer first.

Be aware that recording and publishing conversations may require consent under local law,
and copyrighted content has its own restrictions.

---

## Optional: run whisper-jax in-process

If you have a CUDA-capable GPU and would rather not run a server at all,
`caption_anything.py` runs whisper-jax directly in memory:

```shell
python3 caption_anything.py
```

Install the optional extras on top of `requirements.txt`, and try one of the whisper-jax
examples to confirm it works before running this:

```shell
pip install -r optional-jax-requirements.txt
```

whisper-jax is not published on PyPI, so pip builds it from its git repository. JAX
preallocates most of your GPU RAM to avoid fragmentation; to turn that off:

```shell
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 caption_anything.py
```

Monitor GPU use with `nvidia-smi` or [jax-smi](https://github.com/ayaka14732/jax-smi), and
switch to a smaller checkpoint if you run out of memory.

---

## Settings

Everything is plain Python, so edit the files directly.

**`interface.py`** controls the recording:

| Setting | Default | Notes |
|---|---|---|
| `sample_rate` | `16000` | `22050` saves space for voice-only recordings |
| `channels` | `1` | mono is plenty for speech |
| `chunk_time` | `2` | seconds per chunk; larger is more accurate but slower |
| `max_duration` | `120 * 60` | auto-stop after this many seconds |
| `task` | `"transcribe"` | `"translate"` produces English captions from other languages |

**`tqdm_loader.py`** (whisper-jax path only) picks the model:

```python
checkpoint = "openai/whisper-small.en"
```

Use something larger like `openai/whisper-large-v2` for better translation if you have the
VRAM. The small models have limited language ability.

**`style.css`** controls the caption appearance. The classes `.warning`, `.info`, and
`.trans` are applied to the caption box as state changes, so set your font, color, and size
there.

**Model choice for whisper-server** matters too. `ggml-tiny.en.bin` is fine for English;
add `-l <lang>` for other languages and `--translate` to force translation. Compile
whisper.cpp with CUDA for the best speed.

---

## What this is not

Not a dictation app, and not a full recording app. For dictation see
[whisper_dictation](https://github.com/themanyone/whisper_dictation); for recording and
editing audio, use [Audacity](https://sourceforge.net/projects/audacity/).

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| *"No Gradio server at localhost:7860..."* | whisper-server isn't running, or is on a port the client doesn't try (llama-server on `9931` is the last fallback) |
| Captions are stuck on *"Loading language model..."* | whisper-jax is still compiling; wait, or use the server path |
| Crash about `style.css` before the window opens | launched from a different directory than the project root |
| Nothing transcribed, only `[BLANK_AUDIO]` dropped | no audio is reaching the selected device; check your mixer |
| Out of GPU memory | smaller `checkpoint`, or `XLA_PYTHON_CLIENT_PREALLOCATE=false` |

---

## Credits

Originally made for watching educational videos whose presenters had a strong accent.
Built on [whisper.cpp](https://github.com/ggerganov/whisper.cpp) and
[whisper-jax](https://github.com/sanchit-gandhi/whisper-jax/).

Copyright (C) 2024-2027 Henry Kroll III, www.thenerdshow.com.
See [LICENSE](LICENSE) for details (GPL v2 or later).

- GitHub https://github.com/themanyone
- YouTube https://www.youtube.com/themanyone
- Mastodon https://mastodon.social/@themanyone
- [TheNerdShow.com](http://thenerdshow.com/)