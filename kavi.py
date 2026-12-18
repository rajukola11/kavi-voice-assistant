"""
Kavi: speak -> faster-whisper (local GPU) -> LLM picks a tool -> Python runs it -> Piper speaks the reply (local).
Hands-free: say "Kavi, open Chrome". For 8 seconds after a reply, follow-ups don't need "Kavi".

Setup:
    sudo apt install libportaudio2 alsa-utils
    pip install piper-tts
    mkdir -p voices && cd voices
    wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
    wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
    cd ..
    pip install -r requirements.txt
    .env holds OPENAI_API_KEY and OPENAI_MODEL (never put the key in code)
    python3 kavi.py
"""

from dotenv import load_dotenv
load_dotenv()

import json
import os
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from env; the model never sees it
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
HOME = Path.home()
WHISPER = None     # set in main()
THRESHOLD = 0.01   # set in main()

# Only these apps can be opened. Add more as you need them.
ALLOWED_APPS = {
    "chrome": ["google-chrome"],
    "firefox": ["firefox"],
    "brave": ["brave-browser"],
    "vscode": ["code"],
    "terminal": ["gnome-terminal"],
    "files": ["nautilus"],
}

# Apps Kavi may close, and their process names. VS Code and terminal are left out
# on purpose: closing them would kill Kavi itself.
CLOSABLE_APPS = {
    "chrome": "chrome",
    "firefox": "firefox",
    "brave": "brave",
    "files": "nautilus",
}

# Never touch these, even inside home.
BLOCKED = [".ssh", ".gnupg", ".env", ".mozilla", ".config/google-chrome", ".aws"]


# ---------- tools (your Python does the real work) ----------

def open_app(name: str) -> str:
    cmd = ALLOWED_APPS.get(name)
    if not cmd:
        return f"'{name}' is not allowed. Allowed: {list(ALLOWED_APPS)}"
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return f"Opened {name}."


def close_app(name: str) -> str:
    proc = CLOSABLE_APPS.get(name)
    if not proc:
        return f"'{name}' can't be closed by Kavi. Closable: {list(CLOSABLE_APPS)}"
    r = subprocess.run(["pkill", "-x", proc])
    return f"Closed {name}." if r.returncode == 0 else f"{name} wasn't running."


def set_volume(percent: int) -> str:
    percent = max(0, min(100, int(percent)))
    subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"])
    return f"Volume set to {percent}%."


def create_folder(path: str) -> str:
    target = (HOME / path).resolve()
    if not str(target).startswith(str(HOME)):
        return "Refused: only inside your home folder."
    if any(b in str(target.relative_to(HOME)) for b in BLOCKED):
        return "Refused: protected location."
    if not confirm(f"Should I create the folder {target.name}? Say yes or no."):
        return "Cancelled by user."
    target.mkdir(parents=True, exist_ok=True)
    return f"Created {target}."


def confirm(question: str) -> bool:
    """Ask out loud and wait up to 6 seconds for a spoken yes."""
    speak(question)
    answer = hear(WHISPER, THRESHOLD, max_wait=6).lower()
    print(f"  (answer: {answer or 'nothing'})")
    return any(w in answer for w in ("yes", "yeah", "yep", "ja", "sure", "do it"))


TOOLS_IMPL = {"open_app": open_app, "close_app": close_app, "set_volume": set_volume, "create_folder": create_folder}

TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Open an application. For a browser, use the one the user names (chrome, firefox or brave).",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": list(ALLOWED_APPS)}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "close_app",
        "description": "Close an application that is running.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": list(CLOSABLE_APPS)}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "set_volume",
        "description": "Set system volume in percent (0-100).",
        "parameters": {"type": "object", "properties": {
            "percent": {"type": "integer"}}, "required": ["percent"]}}},
    {"type": "function", "function": {
        "name": "create_folder",
        "description": "Create a folder, path relative to the user's home.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
]

SYSTEM = ("You are Kavi, Raju's personal assistant on his Ubuntu laptop. "
          "Use the tools when he asks for a task. Otherwise just chat normally and answer his questions. "
          "Your replies are spoken aloud, so keep them short and natural, one or two sentences, no lists or markdown.")


# ---------- voice (runs fully on your laptop, audio never leaves it) ----------

SAMPLE_RATE = 16000
BLOCK = 480                 # 30 ms of audio per block
END_SILENCE = 0.8           # seconds of quiet that mean "he's done talking"
MAX_UTTERANCE = 15          # seconds, safety cap
AWAKE_SECONDS = 8           # after a reply, follow-ups don't need "Kavi"
WAKE_WORDS = ("kavi", "kabi", "cavi", "kavy", "kavee", "kavvy", "cavvy", "gavi", "kahvi", "kobi")


def load_whisper():
    try:
        m = WhisperModel("small", device="cuda", compute_type="float16")
        print("Whisper on GPU.")
    except Exception as e:
        print(f"GPU failed ({e}). Using CPU, slower.")
        m = WhisperModel("small", device="cpu", compute_type="int8")
    return m


def calibrate() -> float:
    """Measure room noise for 1 second and set the speech threshold above it."""
    print("Measuring room noise, stay quiet for a second...")
    audio = sd.rec(SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    noise = float(np.sqrt(np.mean(audio ** 2)))
    return max(0.01, noise * 3)


def record_utterance(threshold: float, max_wait: float | None = None):
    """Wait for speech, record until he stops talking. Returns audio or None."""
    preroll, voiced = deque(maxlen=10), []
    started, silent_blocks, waited_blocks = False, 0, 0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK) as stream:
        while True:
            block, _ = stream.read(BLOCK)
            block = block.flatten()
            loud = float(np.sqrt(np.mean(block ** 2))) > threshold
            if not started:
                preroll.append(block)
                if loud:
                    started, voiced = True, list(preroll)
                else:
                    waited_blocks += 1
                    if max_wait and waited_blocks * 0.03 > max_wait:
                        return None
                continue
            voiced.append(block)
            silent_blocks = 0 if loud else silent_blocks + 1
            if silent_blocks * 0.03 > END_SILENCE or len(voiced) * 0.03 > MAX_UTTERANCE:
                break
    audio = np.concatenate(voiced)
    return audio if len(audio) > SAMPLE_RATE * 0.4 else None


def transcribe(whisper, audio) -> str:
    segments, _ = whisper.transcribe(audio, language="en", vad_filter=True, initial_prompt="Kavi")
    return " ".join(s.text for s in segments).strip()


def strip_wake_word(text: str):
    """'Kavi, open Chrome' -> 'open Chrome'. 'Kavi' -> ''. No wake word -> None."""
    words = text.split()
    for i, w in enumerate(words[:2]):  # "Kavi ..." or "Hey Kavi ..."
        if w.lower().strip(",.!?") in WAKE_WORDS:
            return " ".join(words[i + 1:]).strip(" ,.!?")
    return None


def hear(whisper, threshold, max_wait=None) -> str:
    audio = record_utterance(threshold, max_wait)
    return transcribe(whisper, audio) if audio is not None else ""


# ---------- speaking (Piper, runs locally on CPU) ----------

PIPER_MODEL = Path(__file__).parent / "voices" / "en_US-lessac-medium.onnx"


def speak(text: str):
    print("Kavi:", text)
    if not text:
        return
    if shutil.which("piper") and PIPER_MODEL.exists():
        audio = subprocess.run(["piper", "--model", str(PIPER_MODEL), "--output-raw"],
                               input=text.encode(), capture_output=True).stdout
        subprocess.run(["aplay", "-q", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"], input=audio)
    elif shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", text])  # robotic fallback


# ---------- main loop ----------

STOP_PHRASES = {"quit", "exit", "stop kavi", "bye kavi", "goodbye"}


def ask_llm(messages, text) -> str:
    messages.append({"role": "user", "content": text})
    resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS_SCHEMA)
    msg = resp.choices[0].message
    messages.append(msg)
    if not msg.tool_calls:
        return msg.content
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments or "{}")
        fn = TOOLS_IMPL.get(call.function.name)
        result = fn(**args) if fn else "Unknown tool."
        print(f"  [{call.function.name}] {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    final = client.chat.completions.create(model=MODEL, messages=messages)
    reply = final.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})
    return reply


def main():
    global WHISPER, THRESHOLD
    messages = [{"role": "system", "content": SYSTEM}]
    WHISPER = load_whisper()
    THRESHOLD = calibrate()
    speak("Kavi is ready.")
    print("Say 'Kavi' and then your command. Say 'bye Kavi' to stop.")
    awake_until = 0.0

    while True:
        text = hear(WHISPER, THRESHOLD)
        if not text:
            continue

        if time.time() < awake_until:
            command = text                      # follow-up, no wake word needed
        else:
            command = strip_wake_word(text)
            if command is None:
                print(f"  (ignored: {text})")   # not talking to Kavi
                continue
            if command == "":
                speak("Yes?")
                awake_until = time.time() + AWAKE_SECONDS
                continue

        print(f"You said: {command}")
        if command.lower().strip(" .!") in STOP_PHRASES:
            speak("Bye Raju.")
            break

        speak(ask_llm(messages, command))
        awake_until = time.time() + AWAKE_SECONDS


if __name__ == "__main__":
    main()