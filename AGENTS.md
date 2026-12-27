# AGENTS.md

Guidance for agents working in `caption_anything`.

## What this is

A small, dependency-light GTK 4 / libadwaita desktop app that captures audio from a
selected input device (typically a PulseAudio *monitor* source, i.e. whatever is playing
through the speakers), transcribes it in 2-second chunks, shows live captions
in a single-line window, and on "Stop/Save" writes the audio plus four transcript formats.

There is **no build system, no packaging, no CI, and no dependency
manager config** (no `pyproject.toml`, `setup.py`, `Makefile`, `tox.ini`,
`.pre-commit-config.yaml`). Files are run directly as Python scripts. Do not invent a build
step. The only test runner is pytest, invoked as documented under "Tests" below.

## Running

```bash
python3 caption_anything.py     # in-process whisper-jax transcription (needs whisper_jax + GPU)
python3 caption_client.py       # network transcription (Gradio, whisper.cpp server, or llama-server)
```

Both are plain scripts: module-level `app = MyApp(...)`, then `app.run(sys.argv)`.
There is no `main()` function and no CLI argument parsing. Because the run happens at
import time, importing these two modules opens a window; the test suite loads them through
`tests/support.py` instead (see below).

`interface.py` resolves `style.css` next to the module (`os.path.dirname(os.path.abspath(__file__))`),
so the CSS loads regardless of the launch directory. Recording output still lands in the
**current working directory**, so launching from the repository root remains the convention
for where the saved files end up.

### Backends

| Entry point | Transcription | Requirements |
|---|---|---|
| `caption_anything.py` | in-process whisper-jax via `tqdm_loader.py` | `whisper_jax`, `jax`, CUDA-capable GPU |
| `caption_client.py` | HTTP to a running server | `gradio_client`, `requests` |

`caption_client.py` auto-detects the backend **once**, on the first chunk, and caches the
choice in module globals (`client_type`, `whisper_port`, `llama_model`):

1. `http://localhost:7860/` — if the response body contains "gradio", use `Client(...).predict`.
2. otherwise probe `8080`, then `7777` — first one that answers is treated as whisper.cpp
   and POSTed to `/inference`.
3. otherwise probe `http://127.0.0.1:9931/v1/models` for a llama-server: the first model
   whose `architecture.input_modalities` includes `"audio"` (the probe technique from
   `/home/k/t/ask/listen.py`) stands in for whisper.cpp, receiving each chunk as a base64
   `input_audio` part of an OpenAI-style `/v1/chat/completions` POST with a
   transcribe-verbatim system prompt.

So the whisper.cpp server must already be listening. A user unit exists on this machine at
`~/.config/systemd/user/whisper.service`, running `whisper-server` on port **7777** with
`ggml-small-q4_k.bin`. A llama-server with an audio model (e.g. `LFM3-Omni-2B-Q4_0`) also
runs here on port **9931**, so the fallback path is live on this machine.

## Architecture

Three files cooperate; the split is inheritance-based, not composition:

- **`interface.py`** — `MainWindow(Gtk.ApplicationWindow)`. All GTK UI, device selection,
  the recording thread, and file/caption export. Contains **no** transcription logic.
- **`caption_anything.py`** and **`caption_client.py`** — each defines
  `cpWindow(MainWindow)` overriding only `transcribe()` and `get_pipeline()`, plus its own
  `MyApp(Adw.Application)`. This subclass is the *only* extension point; keep new backends in
  that shape rather than editing `interface.py`.

### Control flow

```
MainWindow.__init__
  ├─ builds UI: DropDown of microphones, GtkEntry caption box, HeaderBar
  │            (file-name entry, "Transcribe", "Stop/Save", hamburger/About)
  └─ starts threading.Thread(target=self.get_pipeline)   # subclass override decides
                                                        # what "ready" means

"Transcribe" clicked → record_audio()
  ├─ guards on self.allow_transcribing (prevents double-start)
  └─ starts daemon thread → recording_thread()

recording_thread()  [background thread]
  ├─ sc.get_microphone(self.input_id, True)     # True = include_loopback
  ├─ loop until self.stop_event is set:
  │        record 2 s chunk (channels * sample_rate * chunk_time frames)
  │        append chunk to self.recording        # audio kept in RAM
  │        skip dispatch if chunk_is_silent()    # silence stays in the wav only
  │        write chunk to a NamedTemporaryFile(.wav)
  │        GLib.idle_add(self.transcribe, path, start, end)
  └─ stop when elapsed > max_duration (120 min default)

transcribe()  [GTK main thread, from idle_add]
  ├─ backend-specific: decode + transcribe, then os.remove(temp file)
  └─ append [start_time, end_time, text] to self.text, update caption entry

"Stop/Save" clicked → stop_audio() → (overwrite dialog if needed) → write_file()
  └─ np.concatenate(self.recording) → .wav, then .txt / .srt / .tsv / .vtt
```

Because transcription is dispatched with `GLib.idle_add`, **it runs on the GTK main thread**.
Each 2-second chunk blocks the UI for the duration of inference. This is intentional
(the previous code used `GLib.idle_add(self.show_caption, ...)` from the worker thread);
do not "fix" it by moving work back to the recording thread without re-checking GTK
thread-safety.

`self.allow_transcribing` is the re-entrancy lock: cleared on start, restored only at the
end of `write_file()`. It is set `True` by `get_pipeline()` in both subclasses.

### Tunables

`interface.py` module globals are the app settings, documented in-code:
`sample_rate = 16000`, `channels = 1`, `chunk_time = 2`, `max_duration = 120 * 60`,
`silence_threshold_db = -38`. Chunks at or below that RMS level are kept in the saved
wav but never dispatched to a backend (`chunk_is_silent`, the listen.py technique):
room tone costs nothing and audio LLMs hallucinate captions out of it.
Note `chunk_time` only scales the *recording* chunk length; `tqdm_loader.CHUNK_LENGTH_S = 30`
is the Whisper model's own chunk window and must not be casually changed.

Model selection lives in `tqdm_loader.py`: `checkpoint = "openai/whisper-small.en"`,
`dtype=jnp.bfloat16`, `BATCH_SIZE = 1`.

## Tests

`tests/` is a pytest suite that needs **no GPU, no whisper-jax, and no running server**.
It covers only the parts that break when dependencies or Whisper output change: the export
formats, backend auto-detection, hallucination filtering, the `ffmpeg_read` decode step,
the recording thread's stop/silence handling, and the dependency lists.

```bash
python3 -m pytest tests -q          # from the repository root; a few seconds
```

Design notes that matter if you extend it:

- GTK windows are never created. `MainWindow` methods are called on duck-typed fakes
  (`interface.MainWindow.write_file(fake, ...)`) because they only touch plain attributes.
  This keeps the suite headless and fast.
- `tests/support.py` provides `load_entry()` (compiles a source file and drops the
  module-level `app.run(...)` so importing an entry point does not open a window) and
  `stubbed_modules()` (installs fake modules in `sys.modules` for the duration of a
  block); `load_jax_entry()` uses it to stub `tqdm_loader`, so no JAX import happens.
- `sys.argv` must have at least two elements before `interface` is imported: `soundcard`
  reads `sys.argv[1]` at import time and raises `IndexError` otherwise. `conftest.py` fixes
  this for the suite.

## Gotchas

These cost real time. Verify before assuming a bug is yours.

- **Never clean up test output by listing the working directory.** An earlier probe deleted
  the whole tree with a `startswith("")` filter. Run scratch scripts from `/tmp` and delete
  only files you created by name.

- **Dependencies are split in two files.** `requirements.txt` is the core set both entry
  points need (`gradio_client`, `numpy`, `PyGObject`, `Requests`, `soundcard`, `soundfile`);
  `optional-jax-requirements.txt` is the in-process backend only (`jax`, `transformers`, and
  `whisper-jax`, which is not on PyPI so it installs from git). `matplotlib` was dropped:
  nothing in the app imports it, only the scratch `test/plot_mic.py`.

- **`README.md` has been rewritten and is newer than the committed version.** It is the
  current, authoritative description of intent and settings, and it deliberately leads with
  the whisper.cpp server path rather than whisper-jax. Trust it over inference from the code.

- **`caption` is a fourth, untracked variant** of `caption_anything.py` (matched by the
  `caption` rule in `.gitignore`). It wraps `app.run()` with
  `os.system("systemctl --user start/stop whisper")`. Its post-run cleanup calls
  `logging.debug(...)` but never imports `logging`, so it raises `NameError` after the
  window closes. Treat `caption_anything.py` as the canonical file; don't "fix" `caption`
  unless asked, and don't commit it.

- **`interface.py:170` references an undefined global `app`** (`Adw.AboutWindow(transient_for=app.get_active_window())`).
  `app` is defined in the entry scripts, not in `interface.py`, so the About menu item
  raises `NameError`. Pre-existing pyflakes error — not something you introduced.

- **`self.recording` and `self.text` are created inside `recording_thread()`, not in
  `__init__`.** Clicking "Stop/Save" before ever clicking "Transcribe" raises
  `AttributeError` at `if len(self.recording):`.

- **Enabling timestamps crashes.** `tqdm_loader.tqdm_generate` formats timestamps with
  `format_timestamp`, which is never defined or imported (pyflakes error). The
  `return_timestamps` parameter is threaded through correctly, but setting it to `True`
  raises `NameError`. Keep it `False`.

- **`init_pipeline()` must run before `tqdm_generate()`.** `tqdm_generate` depends on the
  module global `step` computed by `init_pipeline`. With the default `step = 0`,
  `np.arange(0, n, 0)` throws, and a bare `except:` swallows it and rebinds
  `all_chunk_start_idx = inputs` (a dict), producing a confusing downstream `KeyError`.
  Don't trust that `except` clause.

- **`import soundcard` has a side effect and is fragile.** It constructs a PulseAudio context
  at import time, and `_infer_program_name()` reads `sys.argv[1]`. Consequently
  `python3 -c "import interface"` fails with `IndexError: list index out of range`. Always
  exercise the code by running an actual script file, never `-c`.

- **Hallucination filtering differs between entry points.** `caption_anything.py` drops only
  `"you"`; `caption_client.py` drops `"you"` and `"[BLANK_AUDIO]"`. When editing filters,
  update both or they will silently diverge.

- **`test/tqdm_test.py` is broken**: it does `pipeline = init_pipeline()`, but
  `init_pipeline` returns `None`, so the following `pipeline.feature_extractor` fails.

- **`test/` is not a test suite.** It contains standalone ad-hoc GTK prototypes
  (`dropdown.py`, `st.py`, `rec_gtk.py`, `plot_mic.py`, `cpp.py`, ...) predating the
  `interface.py` split. They use **`sounddevice`**, while the app uses **`soundcard`**
  (`sounddevice` is not in `requirements.txt`), so treat them as reference/scratch code,
  not as passing checks. `test/fail/` is a pile of known-nonworking experiments. Nothing
  here is runnable as a suite and nothing imports pytest. The real suite is `tests/`.

- **Lint noise is pre-existing; do not chase it.** `ruff check .` reports 93 errors and
  `ruff check --select F .` reports 19 on a clean tree. The `##`-prefixed GPL header in
  every file triggers pycodestyle E266 by design, and `import sys, os` / `import os, sys`
  multi-import style is deliberate. Only worry about errors in lines you actually changed.
  There is no ruff config file; defaults apply.

- **JAX preallocates ~90% of GPU RAM.** Prefix runs with
  `XLA_PYTHON_CLIENT_PREALLOCATE=false python3 caption_anything.py` if that is a problem.

## Verifying changes

Automated checks are the pytest suite plus static analysis:

```bash
python3 -m pytest tests -q
python3 -m py_compile caption_anything.py caption_client.py interface.py tqdm_loader.py
ruff check --select F .          # pyflakes only; compare against the known-error baseline
python3 caption_client.py        # runnable here; needs a whisper.cpp server on 7777/8080
```

Manual pass for `caption_anything.py` (requires `whisper_jax`, which is **not installed** in
the current environment — `ModuleNotFoundError: No module named 'whisper_jax'`): launch, pick
a monitor device in the dropdown, click Transcribe, watch captions appear, click Stop/Save with
a filename, then confirm `<name>.wav`, `.txt`, `.srt`, `.tsv`, `.vtt` were written.

Note the export logic in `write_file`: if the typed filename has no extension it appends
`.wav`, and the four transcript paths are derived by stripping the last 4 characters
(`filename[:-4]`) — so a name like `notes.wav` yields `notes.txt`. Filenames are written into
the **current working directory**, another reason to run from the repo root.

## Environment

- Python 3.14 at `/usr/bin/python3`; user packages in `~/.local/lib/python3.14/site-packages`.
  No venv or conda env is currently active for this project. `pytest` 8.3.5 is available.
- Present: `gi`/GTK 4, `soundfile`, `transformers`, `jax` 0.8.1, `gradio_client`, `requests`,
  `ffmpeg` at `/usr/bin/ffmpeg`.
- Absent: `whisper_jax`, `soundcard` (importable but errors without a script argument),
  `sounddevice`.
- `requirements.txt` is the core dependency list (`gradio_client`, `numpy`, `PyGObject`,
  `Requests`, `soundcard`, `soundfile`) and `optional-jax-requirements.txt` adds the whisper-jax
  backend (`jax`, `transformers`, `whisper-jax` from git).
- `img/wyh.png` and `test/` are untracked local artifacts. `main.log` was an unrelated
  `llama.cpp` log, not this app's output.
- `distcc_test.sh` is a one-liner wrapper: `distcc ~/.conda/envs/gcc12/bin/cc "$@"`.
  It is for building `whisper.cpp` with CUDA, not part of this app.

## Style conventions

- Every file starts with `#!/usr/bin/env python` and is `chmod +x`.
- GPL v2-or-later header as a `##` comment block; keep it when creating new files.
- Handler methods are prefixed `on_` and match GTK signal signatures
  (`on_device_notify(self, dropdown, _pspec)`, `on_open_about(self, action, param)`);
  unused parameters are underscore-prefixed.
- Callbacks passed to `idle_add` / used as `return False` guards follow the GTK convention of
  returning `False` to avoid repeating (`show_caption`).
- Tunables are module-level: `SCREAMING_CASE` in `tqdm_loader.py` (`BATCH_SIZE`,
  `CHUNK_LENGTH_S`), lowercase snake_case in `interface.py` (`sample_rate`, `chunk_time`).
- Comments explain *why* rather than *what* (`# correct for load time`,
  `# Larger is more-accurate, slower`). Match that register; the codebase is comment-dense.
- Indentation is 4 spaces; line length is not enforced (the 79-char pycodestyle limit is
  routinely exceeded).
