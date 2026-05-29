"""
WhisprScript
Local press-to-talk dictation with Whisper (no cloud required).

Setup:
    pip install pyperclip pystray pillow keyboard python-dotenv sounddevice numpy faster-whisper

Usage:
    1. Run: python whisprscript.py
    2. Click into any text field
    3. Press Pause to start recording, press Pause again to stop
    4. Final transcript is pasted when you stop
"""

import os
import sys
import time
import threading
import keyboard
import pyperclip
import pystray
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import ctypes
import ctypes.wintypes as wintypes
import queue
import tkinter as tk
from PIL import Image, ImageDraw

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

# ----------------------------------------------
# CONFIGURATION
# ----------------------------------------------

if load_dotenv is not None:
    load_dotenv()

PAUSE_KEY = "pause"
USE_WIN_HOTKEY = os.environ.get("USE_WIN_HOTKEY", "true").lower() in ("1", "true", "yes", "y")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WHISPER_LIVE_MODEL = os.environ.get("WHISPER_LIVE_MODEL", "base")
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en")
SAMPLE_RATE = 16000
CHANNELS = 1
INPUT_DEVICE = os.environ.get("AUDIO_INPUT_DEVICE", "").strip()
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_BEAM_SIZE = int(os.environ.get("WHISPER_BEAM_SIZE", "1"))
WHISPER_BEST_OF = int(os.environ.get("WHISPER_BEST_OF", "1"))
WHISPER_VAD_FILTER = os.environ.get("WHISPER_VAD_FILTER", "true").lower() in ("1", "true", "yes", "y")

LIVE_TRANSCRIPT_ENABLED = os.environ.get("LIVE_TRANSCRIPT", "true").lower() in ("1", "true", "yes", "y")
LIVE_TRANSCRIPT_INTERVAL_SEC = float(os.environ.get("LIVE_TRANSCRIPT_INTERVAL_SEC", "3.0"))
LIVE_TRANSCRIPT_MAX_SECONDS = float(os.environ.get("LIVE_TRANSCRIPT_MAX_SECONDS", "12.0"))
LIVE_TRANSCRIPT_MIN_SECONDS = float(os.environ.get("LIVE_TRANSCRIPT_MIN_SECONDS", "0.6"))

PASTE_FINAL_TRANSCRIPT = os.environ.get("PASTE_FINAL_TRANSCRIPT", "true").lower() in ("1", "true", "yes", "y")

STATUS_WINDOW_ENABLED = os.environ.get("STATUS_WINDOW", "true").lower() in ("1", "true", "yes", "y")
STATUS_WINDOW_WIDTH = int(os.environ.get("STATUS_WINDOW_WIDTH", "260"))
STATUS_WINDOW_HEIGHT = int(os.environ.get("STATUS_WINDOW_HEIGHT", "70"))
STATUS_WINDOW_MARGIN = int(os.environ.get("STATUS_WINDOW_MARGIN", "18"))

BEEP_ON_START = os.environ.get("BEEP_ON_START", "true").lower() in ("1", "true", "yes", "y")
BEEP_ON_STOP = os.environ.get("BEEP_ON_STOP", "true").lower() in ("1", "true", "yes", "y")
BEEP_FREQ_START = int(os.environ.get("BEEP_FREQ_START", "880"))
BEEP_FREQ_STOP = int(os.environ.get("BEEP_FREQ_STOP", "660"))
BEEP_DURATION_MS = int(os.environ.get("BEEP_DURATION_MS", "500"))
BEEP_VOLUME = float(os.environ.get("BEEP_VOLUME", "0.25"))

# ----------------------------------------------
# STATE
# ----------------------------------------------

STATE_IDLE = "idle"
STATE_LISTENING = "listening"
STATE_PROCESSING = "processing"

state_lock = threading.Lock()
current_state = STATE_IDLE
recording_active = False
processing_active = False
tray_icon = None

STATE_COLORS = {
    STATE_IDLE: (120, 120, 120),
    STATE_LISTENING: (0, 180, 120),
    STATE_PROCESSING: (220, 140, 0),
}

STATE_TITLES = {
    STATE_IDLE: "WhisprScript (Idle)",
    STATE_LISTENING: "WhisprScript (Listening)",
    STATE_PROCESSING: "WhisprScript (Processing)",
}

STATE_TOOLTIPS = {
    STATE_IDLE: "Idle",
    STATE_LISTENING: "Recording…",
    STATE_PROCESSING: "Transcribing…",
}

recording_lock = threading.Lock()
audio_frames = []
audio_stream = None

# Two model instances so live and final transcription never block each other.
# whisper_model_final: uses WHISPER_DEVICE (e.g. cuda) for high-quality final pass.
# whisper_model_live:  always CPU/int8 for cheap, low-latency live previews.
whisper_model_final = None
whisper_model_live = None
whisper_final_load_lock = threading.Lock()
whisper_live_load_lock = threading.Lock()
transcribe_lock = threading.Lock()       # serialises final transcriptions
transcribe_live_lock = threading.Lock()  # non-blocking guard for live transcriptions

live_text_lock = threading.Lock()
live_text = ""

app_mutex = None
status_queue = queue.Queue()
status_thread = None

# ----------------------------------------------
# CORE FUNCTIONS
# ----------------------------------------------


def set_state(new_state: str):
    global current_state
    with state_lock:
        current_state = new_state
        icon = tray_icon
    if icon is not None:
        icon.icon = create_tray_icon(new_state)
        icon.title = STATE_TITLES.get(new_state, "WhisprScript")
        icon.tooltip = STATE_TOOLTIPS.get(new_state, "")
    if STATUS_WINDOW_ENABLED:
        try:
            status_queue.put_nowait({"type": "state", "value": new_state})
        except Exception:
            pass


def load_whisper_model_final():
    global whisper_model_final
    with whisper_final_load_lock:
        if whisper_model_final is None:
            print(f"[Info] Loading Whisper model (final): {WHISPER_MODEL} on {WHISPER_DEVICE}")
            whisper_model_final = WhisperModel(
                WHISPER_MODEL,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )
    return whisper_model_final


def load_whisper_model_live():
    global whisper_model_live
    with whisper_live_load_lock:
        if whisper_model_live is None:
            print(f"[Info] Loading Whisper model (live): {WHISPER_LIVE_MODEL} on cpu")
            whisper_model_live = WhisperModel(
                WHISPER_LIVE_MODEL,
                device="cpu",
                compute_type="int8",
            )
    return whisper_model_live


def preload_models():
    """Pre-warm both models at startup so first dictation has no delay."""
    load_whisper_model_final()
    load_whisper_model_live()
    print("[Info] Models preloaded and ready.")


def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[Warn] Audio status: {status}")
    with recording_lock:
        audio_frames.append(indata.copy())


def start_recording():
    global audio_stream
    with recording_lock:
        audio_frames.clear()
    try:
        device = None
        if INPUT_DEVICE:
            try:
                device = int(INPUT_DEVICE)
            except Exception:
                device = INPUT_DEVICE
        audio_stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            device=device,
            callback=audio_callback,
        )
        audio_stream.start()
        return True
    except Exception as e:
        print(f"[Error] Failed to start recording: {e}")
        return False


def stop_recording():
    global audio_stream
    try:
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()
            audio_stream = None
    except Exception as e:
        print(f"[Error] Failed to stop recording: {e}")

    with recording_lock:
        if not audio_frames:
            return None
        audio = np.concatenate(audio_frames, axis=0)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    duration = len(audio) / float(SAMPLE_RATE)
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) > 0 else 0.0
    print(f"[Info] Captured audio: {duration:.2f}s, RMS={rms:.4f}")

    return audio.astype(np.float32)


def get_audio_snapshot(max_seconds: float):
    with recording_lock:
        if not audio_frames:
            return None
        audio = np.concatenate(audio_frames, axis=0)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    max_samples = int(max_seconds * SAMPLE_RATE)
    if len(audio) > max_samples:
        audio = audio[-max_samples:]

    return audio.astype(np.float32)


def transcribe_audio(audio: np.ndarray, log_time: bool = True) -> str:
    model = load_whisper_model_final()
    with transcribe_lock:
        try:
            start = time.time()
            segments, info = model.transcribe(
                audio,
                language=WHISPER_LANGUAGE if WHISPER_LANGUAGE else None,
                beam_size=WHISPER_BEAM_SIZE,
                best_of=WHISPER_BEST_OF,
                vad_filter=WHISPER_VAD_FILTER,
            )
            text = "".join(segment.text for segment in segments).strip()
            if log_time:
                elapsed = time.time() - start
                print(f"[Info] Transcription time: {elapsed:.2f}s")
            return text
        except Exception as e:
            print(f"[Error] Whisper transcription failed: {e}")
            return ""


def transcribe_audio_live(audio: np.ndarray) -> str:
    if not transcribe_live_lock.acquire(blocking=False):
        return ""
    try:
        model = load_whisper_model_live()
        segments, info = model.transcribe(
            audio,
            language=WHISPER_LANGUAGE if WHISPER_LANGUAGE else None,
            beam_size=1,
            best_of=1,
            vad_filter=True,
        )
        return "".join(segment.text for segment in segments).strip()
    except Exception:
        return ""
    finally:
        transcribe_live_lock.release()


def paste_text(text: str):
    if not text:
        return
    pyperclip.copy(text)
    time.sleep(0.05)
    keyboard.send("ctrl+v")


def update_live_text(text: str):
    global live_text
    with live_text_lock:
        if text == live_text:
            return
        live_text = text
    if text:
        print(f"[Live] {text}")
    if STATUS_WINDOW_ENABLED:
        try:
            status_queue.put_nowait({"type": "text", "value": text})
        except Exception:
            pass


def live_transcribe_worker():
    while True:
        with state_lock:
            if not recording_active:
                break
        audio = get_audio_snapshot(LIVE_TRANSCRIPT_MAX_SECONDS)
        if audio is not None:
            duration = len(audio) / float(SAMPLE_RATE)
            if duration >= LIVE_TRANSCRIPT_MIN_SECONDS:
                text = transcribe_audio_live(audio)
                if text:
                    update_live_text(text)
        time.sleep(LIVE_TRANSCRIPT_INTERVAL_SEC)


def play_tone(freq: float):
    """Synthesize a smooth sine wave chime with exponential decay."""
    try:
        sr = 44100
        duration = BEEP_DURATION_MS / 1000.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        wave = np.sin(2 * np.pi * freq * t)
        envelope = np.exp(-t * 8.0)
        fade_in = np.ones_like(t)
        fade_samples = int(sr * 0.005)
        fade_in[:fade_samples] = np.linspace(0, 1, fade_samples)
        wave = (wave * envelope * fade_in * BEEP_VOLUME).astype(np.float32)
        sd.play(wave, sr)
    except Exception:
        pass


def play_beep(active: bool):
    try:
        if active and BEEP_ON_START:
            play_tone(BEEP_FREQ_START)
        if not active and BEEP_ON_STOP:
            play_tone(BEEP_FREQ_STOP)
    except Exception:
        pass


def process_audio(audio: np.ndarray):
    global processing_active
    try:
        if audio is None or audio.size == 0:
            print("[Info] No audio captured. Skipping.")
            return

        transcript = transcribe_audio(audio, log_time=True)
        if not transcript:
            print("[Info] Transcription empty. Skipping.")
            return

        print(f"[Transcribed] {transcript[:120]}{'...' if len(transcript) > 120 else ''}")
        update_live_text("")

        if PASTE_FINAL_TRANSCRIPT:
            paste_text(transcript)

    finally:
        with state_lock:
            processing_active = False
        set_state(STATE_IDLE)


def on_pause():
    global recording_active, processing_active
    try:
        with state_lock:
            if processing_active:
                print("[Info] Still processing previous dictation.")
                return
            is_active = recording_active

        if not is_active:
            started = start_recording()
            if not started:
                return
            with state_lock:
                recording_active = True
            update_live_text("")
            set_state(STATE_LISTENING)
            play_beep(True)
            print("[Info] Recording started.")
            if LIVE_TRANSCRIPT_ENABLED:
                threading.Thread(target=live_transcribe_worker, daemon=True).start()
            return

        audio = stop_recording()
        with state_lock:
            recording_active = False
            processing_active = True
        set_state(STATE_PROCESSING)
        play_beep(False)
        print("[Info] Recording stopped. Transcribing...")

        worker = threading.Thread(target=process_audio, args=(audio,), daemon=True)
        worker.start()

    except Exception as e:
        print(f"[Error] Pause handler failed: {e}")


# ----------------------------------------------
# SYSTEM / UI
# ----------------------------------------------


def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2])


def run_status_window():
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.92)

    bg = rgb_to_hex(STATE_COLORS.get(STATE_IDLE, (120, 120, 120)))
    root.configure(bg=bg)

    title_label = tk.Label(
        root,
        text=STATE_TITLES.get(STATE_IDLE, "WhisprScript"),
        fg="white",
        bg=bg,
        font=("Segoe UI", 10, "bold"),
        anchor="w",
        padx=10,
        pady=4,
    )
    title_label.pack(fill="x")

    text_label = tk.Label(
        root,
        text="",
        fg="white",
        bg=bg,
        font=("Segoe UI", 9),
        anchor="w",
        padx=10,
        pady=2,
        justify="left",
        wraplength=STATUS_WINDOW_WIDTH - 20,
    )
    text_label.pack(fill="both", expand=True)

    root.update_idletasks()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    x = sw - STATUS_WINDOW_WIDTH - STATUS_WINDOW_MARGIN
    y = sh - STATUS_WINDOW_HEIGHT - STATUS_WINDOW_MARGIN
    root.geometry(f"{STATUS_WINDOW_WIDTH}x{STATUS_WINDOW_HEIGHT}+{x}+{y}")

    with state_lock:
        visible_state = current_state
    with live_text_lock:
        visible_text = live_text
    window_visible = None

    def should_show_window(state: str, text: str) -> bool:
        return state != STATE_IDLE or bool(text.strip())

    def set_window_visibility(visible: bool):
        nonlocal window_visible
        if visible == window_visible:
            return
        if visible:
            root.deiconify()
            root.lift()
        else:
            root.withdraw()
        window_visible = visible

    set_window_visibility(should_show_window(visible_state, visible_text))

    def poll():
        nonlocal visible_state, visible_text
        try:
            while True:
                msg = status_queue.get_nowait()
                if msg.get("type") == "state":
                    visible_state = msg.get("value", STATE_IDLE)
                    color = rgb_to_hex(STATE_COLORS.get(visible_state, STATE_COLORS[STATE_IDLE]))
                    root.configure(bg=color)
                    title_label.configure(text=STATE_TITLES.get(visible_state, "WhisprScript"), bg=color)
                    text_label.configure(bg=color)
                elif msg.get("type") == "text":
                    visible_text = msg.get("value", "")
                    text_label.configure(text=visible_text)
        except queue.Empty:
            pass
        set_window_visibility(should_show_window(visible_state, visible_text))
        root.after(120, poll)

    poll()
    root.mainloop()


def create_tray_icon(state: str):
    color = STATE_COLORS.get(state, STATE_COLORS[STATE_IDLE])
    img = Image.new("RGB", (64, 64), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 8, 44, 40], fill=color)
    draw.rectangle([28, 40, 36, 52], fill=color)
    draw.ellipse([22, 50, 42, 58], fill=color)
    return img


def quit_app(icon, item):
    icon.stop()
    os.kill(os.getpid(), 9)


def run_tray():
    global tray_icon
    icon = pystray.Icon(
        "WhisprScript",
        create_tray_icon(current_state),
        STATE_TITLES.get(current_state, "WhisprScript"),
        menu=pystray.Menu(
            pystray.MenuItem(f"Trigger: {PAUSE_KEY.upper()}", None, enabled=False),
            pystray.MenuItem("Quit", quit_app)
        )
    )
    tray_icon = icon
    icon.run()


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def elevate_and_restart():
    """Relaunch the current script with administrator privileges via UAC."""
    ctypes.windll.shell32.ShellExecuteW(
        None, "runas", sys.executable, " ".join(f'"{a}"' for a in sys.argv), None, 1
    )
    sys.exit(0)


def ensure_single_instance() -> bool:
    global app_mutex
    try:
        app_mutex = ctypes.windll.kernel32.CreateMutexW(None, True, "WhisprScriptMutex")
        if not app_mutex:
            return True
        ERROR_ALREADY_EXISTS = 183
        if ctypes.windll.kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
            return False
    except Exception:
        return True
    return True


def run_keyboard_hook():
    keyboard.add_hotkey(PAUSE_KEY, on_pause, suppress=False, trigger_on_release=False)
    keyboard.wait()


def run_win_hotkey():
    """Register a system-wide hotkey using the Win32 API for better reliability in elevated windows."""
    if PAUSE_KEY.lower() != "pause":
        print("[Warn] Win hotkey only supports PAUSE. Falling back to keyboard hook.")
        return run_keyboard_hook()

    user32 = ctypes.windll.user32
    WM_HOTKEY = 0x0312
    MOD_NOREPEAT = 0x4000
    VK_PAUSE = 0x13
    HOTKEY_ID = 1

    if not user32.RegisterHotKey(None, HOTKEY_ID, MOD_NOREPEAT, VK_PAUSE):
        print("[Warn] RegisterHotKey failed. Falling back to keyboard hook.")
        return run_keyboard_hook()

    print("[Info] Registered Windows hotkey for PAUSE (RegisterHotKey).")
    try:
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                on_pause()
    finally:
        user32.UnregisterHotKey(None, HOTKEY_ID)


# ----------------------------------------------
# ENTRY POINT
# ----------------------------------------------

if __name__ == "__main__":
    if not is_admin():
        elevate_and_restart()

    if not ensure_single_instance():
        print("[ERROR] Another WhisprScript instance is already running. Quit it and try again.")
        sys.exit(1)

    print(f"[WhisprScript] Running (admin={is_admin()}). Press {PAUSE_KEY.upper()} to start/stop dictation.")
    print("[WhisprScript] Right-click the system tray icon to quit.\n")

    preload_thread = threading.Thread(target=preload_models, daemon=True)
    preload_thread.start()

    if STATUS_WINDOW_ENABLED:
        status_thread = threading.Thread(target=run_status_window, daemon=True)
        status_thread.start()

    tray_thread = threading.Thread(target=run_tray, daemon=True)
    tray_thread.start()

    if USE_WIN_HOTKEY and os.name == "nt":
        run_win_hotkey()
    else:
        run_keyboard_hook()
