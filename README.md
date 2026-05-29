# WhisprScript

Local press-to-talk dictation for Windows. Powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper). No cloud, no telemetry, no account.

Press **Pause** to start recording, press **Pause** again to stop — the transcript is pasted into whatever window has focus.

## Features

- **Fully local.** Audio never leaves your machine.
- **Dual-model architecture.** A small CPU model gives you a live preview while you talk; a larger GPU model produces the final transcript without blocking the preview.
- **GPU or CPU.** Use CUDA for `medium` / `large` models, or stay on CPU with `base` / `small`.
- **Tray icon + floating status pill.** Shows idle / listening / processing at a glance.
- **Works in elevated windows.** Auto-elevates to Administrator so the global hotkey survives UAC-protected apps.

## Requirements

- Windows 10 or 11
- Python 3.10+ (tested on 3.14)
- For GPU mode: NVIDIA GPU + CUDA 12.x runtime DLLs (see [GPU setup](#gpu-setup))

## Install

```powershell
git clone https://github.com/marcdlagarde/WhisprScript.git
cd WhisprScript
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` to pick your model size and device. Defaults are conservative (`base` on CPU) and will work without any GPU setup.

## Run

```powershell
python whisprscript.py
```

You'll see a UAC prompt the first time — accept it. After that:

1. Click into any text field (browser, editor, chat app, anything).
2. Press **Pause**. The tray icon turns green and a status pill appears in the bottom-right.
3. Speak.
4. Press **Pause** again. The transcript is pasted into the focused window.

Right-click the tray icon to quit.

## Configuration

All configuration is via `.env` — see [`.env.example`](./.env.example) for the full list. The main knobs:

| Variable | Default | Notes |
|---|---|---|
| `WHISPER_MODEL` | `base` | Final-pass model. `tiny`, `base`, `small`, `medium`, `large-v3`. |
| `WHISPER_LIVE_MODEL` | `base` | Live-preview model. Always runs on CPU; keep it small. |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda`. |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8`, `float16`, `float32`. Use `float16` with `cuda`. |
| `WHISPER_LANGUAGE` | `en` | Whisper language code. Blank = auto-detect. |
| `PASTE_FINAL_TRANSCRIPT` | `true` | If false, copies to clipboard only (no Ctrl+V). |
| `STATUS_WINDOW` | `true` | The floating status pill. |
| `BEEP_ON_START` / `BEEP_ON_STOP` | `true` | Audio cues when recording starts/stops. |

## GPU setup

faster-whisper uses CTranslate2, which needs CUDA 12.x DLLs at runtime — specifically `cublas64_12.dll`, `cublasLt64_12.dll`, and `cudart64_12.dll`. If you have CUDA 12 installed system-wide, you're done. Otherwise, the easiest fix:

```powershell
pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12
```

Then copy `cublas64_12.dll`, `cublasLt64_12.dll`, `nvblas64_12.dll`, and `cudart64_12.dll` from `site-packages/nvidia/.../bin/` into `site-packages/ctranslate2/`. cuDNN is bundled inside CTranslate2 itself; no separate install needed.

With a CUDA-capable GPU and `WHISPER_MODEL=medium` / `WHISPER_DEVICE=cuda` / `WHISPER_COMPUTE_TYPE=float16`, transcription of a 10-second clip typically completes in under a second.

## What this app does to your machine

Be aware before you run it:

- **Auto-elevates to Administrator** via UAC at startup. Required so the global hotkey works inside elevated apps (Task Manager, RegEdit, etc.).
- **Installs a system-wide keyboard hook.** The `keyboard` package and `RegisterHotKey` see all keystrokes while the app runs. Source is in [`whisprscript.py`](./whisprscript.py) — only the Pause key triggers any behavior, but the hook itself is global.
- **Captures your microphone** whenever recording is active. The tray icon and status pill tell you when.
- **Overwrites your system clipboard** every time it pastes a transcript. Whatever you had copied is gone.
- **Sends Ctrl+V to the focused window.** If focus changes between pressing Pause and the paste, the transcript lands in the wrong app.
- **Downloads Whisper models from HuggingFace Hub** on first use of each model. Cached in `%USERPROFILE%\.cache\huggingface`. This is the only outbound network traffic.
- **Echoes live transcripts to stdout.** If you redirect stdout to a logfile, dictated content (including anything sensitive you say) will be written to disk.

## Known limitations / follow-ups

- The single-instance mutex check has a logic edge case — a second instance may slip through in rare conditions.
- `WHISPER_MODEL` is passed verbatim to faster-whisper. Don't paste a `WHISPER_MODEL` value from an untrusted source; a malicious model name could point at an arbitrary HuggingFace repo.
- Quitting via the tray hard-kills the process; the named mutex relies on OS cleanup.

These are tracked for a future release; none affect normal use.

## License

MIT — see [LICENSE](./LICENSE).

## Contributing

Issues and PRs welcome. Please don't commit your `.env`.
