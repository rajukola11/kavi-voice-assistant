"""
Kavi: speak -> faster-whisper (local GPU) -> LLM picks a tool -> Python runs it -> Piper speaks the reply (local).
Hands-free: say "Kavi, open Chrome". For 20 seconds after a reply, follow-ups don't need "Kavi".

Setup:
    sudo apt install libportaudio2 alsa-utils tesseract-ocr xdotool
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
import re
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from openai import AuthenticationError, OpenAI
import mss
import pytesseract
from PIL import Image, ImageDraw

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
    if not shutil.which(cmd[0]):
        return f"{name} is not installed."
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return f"Opened {name}."


# Only these sites can be opened: (home page, search page). Add more as you need them.
ALLOWED_SITES = {
    "linkedin": ("https://www.linkedin.com/", "https://www.linkedin.com/search/results/all/?keywords={}"),
    "linkedin jobs": ("https://www.linkedin.com/jobs/", "https://www.linkedin.com/jobs/search/?keywords={}"),
    "google": ("https://www.google.com/", "https://www.google.com/search?q={}"),
    "youtube": ("https://www.youtube.com/", "https://www.youtube.com/results?search_query={}"),
    "github": ("https://github.com/", "https://github.com/search?q={}"),
    "gmail": ("https://mail.google.com/", "https://mail.google.com/mail/#search/{}"),
}
BROWSERS = ["chrome", "firefox", "brave"]


def open_website(site: str, search: str = "", browser: str = "chrome") -> str:
    """Open an allowed site directly, optionally on its search results."""
    if site not in ALLOWED_SITES:
        return f"'{site}' is not allowed. Allowed: {list(ALLOWED_SITES)}"
    if browser not in BROWSERS:
        return f"'{browser}' is not a browser Kavi can use. Allowed: {BROWSERS}"
    cmd = ALLOWED_APPS[browser]
    if not shutil.which(cmd[0]):
        return f"{browser} is not installed."
    home, results = ALLOWED_SITES[site]
    url = results.format(quote_plus(search.strip())) if search.strip() else home
    subprocess.Popen(cmd + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return f"Opened {site} in {browser}" + (f", searching for '{search.strip()}'." if search.strip() else ".")


def close_app(name: str) -> str:
    proc = CLOSABLE_APPS.get(name)
    if not proc:
        return f"'{name}' can't be closed by Kavi. Closable: {list(CLOSABLE_APPS)}"
    r = subprocess.run(["pkill", "-x", proc])
    return f"Closed {name}." if r.returncode == 0 else f"{name} wasn't running."


def set_volume(percent: int) -> str:
    percent = max(0, min(100, int(percent)))
    r = subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"])
    if r.returncode != 0:
        return "Could not change the volume."
    return f"Volume set to {percent}%."


def create_folder(path: str) -> str:
    target = (HOME / path).resolve()
    if not target.is_relative_to(HOME.resolve()):
        return "Refused: only inside your home folder."
    if any(b in str(target.relative_to(HOME.resolve())) for b in BLOCKED):
        return "Refused: protected location."
    if not confirm(f"Should I create the folder {target.name}? Say yes or no."):
        return "Cancelled by user."
    target.mkdir(parents=True, exist_ok=True)
    return f"Created {target}."


# ---------- screen reading (100% local: screenshot + Tesseract OCR + xdotool) ----------
# Privacy: the screenshot and the text read from it NEVER go to OpenAI.
# The model only sends the word to look for ("Job") and only gets back "clicked" or "not found".

RISKY_WORDS = {"delete", "remove", "pay", "buy", "send", "submit", "transfer", "confirm", "uninstall", "format"}


def _grab(region=None):
    """Screenshot (all monitors, or one region). Returns PIL image and its top-left offset."""
    Shot = getattr(mss, "MSS", None) or mss.mss  # newer mss renamed the class
    with Shot() as sct:
        full = sct.monitors[0]
        mon = full
        if region:  # clamp: a window hanging off the screen edge makes mss fail
            x1, y1 = max(region["left"], full["left"]), max(region["top"], full["top"])
            x2 = min(region["left"] + region["width"], full["left"] + full["width"])
            y2 = min(region["top"] + region["height"], full["top"] + full["height"])
            if x2 > x1 and y2 > y1:
                mon = {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}
        shot = sct.grab(mon)
    return Image.frombytes("RGB", shot.size, shot.rgb), mon["left"], mon["top"]


def _screen_words(region=None):
    """OCR the screen locally, return words with their screen positions (in reading order)."""
    img, left, top = _grab(region)
    gray = img.convert("L")
    gray = gray.resize((gray.width * 2, gray.height * 2))  # upscale helps small UI text
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
    words = []
    for i, w in enumerate(data["text"]):
        w = w.strip()
        if w and float(data["conf"][i]) > 40:
            x = left + (data["left"][i] + data["width"][i] // 2) // 2
            y = top + (data["top"][i] + data["height"][i] // 2) // 2
            words.append((w.lower().strip(".,:;!?()[]\"'"), x, y, w))
    return words, img, left, top


def _active_window_region():
    """Geometry of the focused window, so we don't read the whole screen."""
    try:
        out = subprocess.run(["xdotool", "getactivewindow", "getwindowgeometry", "--shell"],
                             capture_output=True, text=True).stdout
        g = dict(line.split("=") for line in out.split())
        return {"left": int(g["X"]), "top": int(g["Y"]), "width": int(g["WIDTH"]), "height": int(g["HEIGHT"]),
                "id": g["WINDOW"]}
    except Exception:
        return None


def _find(target: str, words):
    """Find a label on screen. Multi-word labels may wrap onto two lines (like 'Raju' over 'Job'),
    so each next word just has to be close to the previous one. Returns (x, y) of its middle, or None."""
    parts = [t.strip(".,:;!?\"'") for t in target.lower().split() if t.strip(".,:;!?\"'")]
    if not parts:
        return None
    for first in (w for w in words if w[0].startswith(parts[0])):
        chain = [first]
        for p in parts[1:]:
            px, py = chain[-1][1], chain[-1][2]
            near = [w for w in words if w[0].startswith(p) and w is not chain[-1]
                    and abs(w[1] - px) < 150 and 0 <= w[2] - py < 40 or
                    (w[0].startswith(p) and abs(w[2] - py) < 8 and 0 < w[1] - px < 200)]
            if not near:
                break
            chain.append(min(near, key=lambda w: abs(w[1] - px) + abs(w[2] - py)))
        if len(chain) == len(parts):
            xs, ys = [w[1] for w in chain], [w[2] for w in chain]
            return sum(xs) // len(xs), sum(ys) // len(ys)
    return None


OWN_WINDOW = None  # set in main(): the window Kavi runs in. It prints your commands, so never click there.


def _clickable_words():
    """Words in the focused window. If that is Kavi's own window, the rest of the screen instead."""
    region = _active_window_region()
    if region and not (OWN_WINDOW and region["id"] == OWN_WINDOW["id"]):
        return _screen_words(region)
    words, img, left, top = _screen_words()
    own = region or OWN_WINDOW
    if own:
        words = [w for w in words if not (own["left"] <= w[1] < own["left"] + own["width"]
                                          and own["top"] <= w[2] < own["top"] + own["height"])]
    return words, img, left, top


DEBUG_SHOT = HOME / ".cache" / "kavi" / "last_click.png"  # local only: last screenshot with a red dot where Kavi clicked


def click_on_screen(text: str) -> str:
    """Find text on screen, click it, then check the screen actually changed."""
    if any(r in text.lower() for r in RISKY_WORDS):
        if not confirm(f"That clicks {text}. Are you sure? Say yes or no."):
            return "Cancelled by user."
    for _ in range(5):
        words, img, left, top = _clickable_words()
        pos = _find(text, words)
        if pos:
            x, y = pos
            subprocess.run(["xdotool", "mousemove", str(x), str(y)])
            time.sleep(0.15)                      # let the app register the hover
            subprocess.run(["xdotool", "click", "1"])
            d = ImageDraw.Draw(img)
            d.ellipse((x - left - 8, y - top - 8, x - left + 8, y - top + 8), outline="red", width=3)
            DEBUG_SHOT.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            img.save(DEBUG_SHOT)
            time.sleep(1.5)                       # did anything happen?
            again = _find(text, _clickable_words()[0])
            if again and abs(again[0] - x) < 6 and abs(again[1] - y) < 6:  # OCR jitters a pixel or two
                return (f"Clicked '{text}', but it is still on the screen in the same place, "
                        "so the click may not have worked.")
            return f"Clicked '{text}' and it is no longer in that place."
        time.sleep(1)
    return f"Couldn't find '{text}' on the screen."


# If any of this is visible, Kavi refuses to read the whole window. Masking single words is not
# enough: OCR splits a key into several pieces.
SECRET_SIGNS = re.compile(
    r"sk-|ghp_|github_pat_|AKIA|xox[bp]-|whsec_|-----BEGIN|\.env\b"
    r"|api[ _-]?key|secret|token|passw|passwor[td]|kennwort", re.IGNORECASE)


def read_screen_aloud() -> str:
    """Read the text of the focused window OUT LOUD, locally. The text is never sent to OpenAI."""
    region = _active_window_region()
    if region is None:
        return "Refused: could not tell which window is focused."
    if OWN_WINDOW and region["id"] == OWN_WINDOW["id"]:
        return "Refused: Kavi's own window is focused. Ask Raju to click the window he wants read."
    words, *_ = _screen_words(region)
    if SECRET_SIGNS.search(" ".join(w[3] for w in words)):  # all words, not just the ones read out
        return "Refused: the window seems to show a key or password, so nothing was read."
    text = " ".join(w[3] for w in words[:80])
    if not text:
        return "Found no readable text on the screen."
    speak(text)
    return f"Read {min(len(words), 80)} words from the screen aloud to Raju. (Content kept private.)"


def confirm(question: str) -> bool:
    """Ask out loud and wait up to 6 seconds for a spoken yes."""
    speak(question)
    answer = hear(WHISPER, THRESHOLD, max_wait=6).lower()
    print(f"  (answer: {answer or 'nothing'})")
    return is_yes(answer)


YES_WORDS = {"yes", "yeah", "yep", "ja", "sure"}
NO_WORDS = {"no", "not", "nope", "nein", "never", "don't", "dont", "cancel", "stop", "wait"}


def is_yes(answer: str) -> bool:
    """Whole words only, and any 'no' word wins: "I'm not sure" is not a yes."""
    words = set(re.findall(r"[a-z']+", answer.lower().replace("\u2019", "'")))
    return bool(words & YES_WORDS or {"do", "it"} <= words) and not words & NO_WORDS


TOOLS_IMPL = {"open_website": open_website, "click_on_screen": click_on_screen, "read_screen_aloud": read_screen_aloud, "open_app": open_app, "close_app": close_app, "set_volume": set_volume, "create_folder": create_folder}

TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Open an application. For a browser, use the one the user names (chrome, firefox or brave).",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": list(ALLOWED_APPS)}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "open_website",
        "description": ("Open a website directly, or its search results. Use this instead of clicking when Raju "
                        "names a site or wants to search. For job searches use 'linkedin jobs'."),
        "parameters": {"type": "object", "properties": {
            "site": {"type": "string", "enum": list(ALLOWED_SITES)},
            "search": {"type": "string", "description": "What to search for. Leave out to open the home page."},
            "browser": {"type": "string", "enum": BROWSERS, "description": "Default chrome."}},
            "required": ["site"]}}},
    {"type": "function", "function": {
        "name": "click_on_screen",
        "description": ("Find visible text on the screen and click it, like a button, a link or a profile name. "
                        "Use it after opening an app when a choice appears, e.g. a Chrome profile picker. "
                        "You cannot see the screen yourself: pass the exact label the user means."),
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "Label to click, e.g. 'Job' or 'Sign in'"}},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "read_screen_aloud",
        "description": ("Read the text in the focused window out loud to Raju. Use when he asks what is on "
                        "the screen. The text is spoken directly and not shown to you."),
        "parameters": {"type": "object", "properties": {}}}},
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
          "Use the tools when he asks for a task, and chain them yourself without asking, "
          "e.g. 'Raju Job profile' means: open_app chrome, then click_on_screen 'Raju Job'. "
          "Chrome is his job browser and shows a profile picker with 'Raju Job' and his other profile. "
          "Clicking a profile name opens that profile, no extra sign-in step is needed. "
          "To open a site or search it, use open_website, not click_on_screen. "
          "Speech recognition mishears names: 'linker in', 'link it in' or 'linked in' means LinkedIn. "
          "You only hear Raju, you cannot see what he types. "
          "You cannot see the screen. Never guess labels like 'Sign in'; if unsure, use read_screen_aloud "
          "or ask Raju which word to click. If a click 'may not have worked', try once more, then tell him. "
          "Otherwise just chat normally. Replies are spoken aloud: one or two short sentences, no lists or markdown.")


# ---------- voice (runs fully on your laptop, audio never leaves it) ----------

SAMPLE_RATE = 16000
BLOCK = 480                 # 30 ms of audio per block
END_SILENCE = 1.3           # seconds of quiet that mean "he's done talking"
MAX_UTTERANCE = 15          # seconds, safety cap
AWAKE_SECONDS = 20          # after a reply, follow-ups don't need "Kavi"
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
    preroll, voiced = deque(maxlen=20), []  # keep 0.6 s before speech so "Kavi" isn't cut off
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
    segments, _ = whisper.transcribe(audio, language="en", vad_filter=True, initial_prompt="Kavi, open LinkedIn, Chrome, Firefox, Brave, YouTube, GitHub, Gmail.")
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

STOP_PHRASES = {"quit", "exit", "bye", "goodbye", "stop"}
KEEP_TURNS = 10  # how many past commands the model still sees


def is_stop(text: str, awake: bool) -> bool:
    """'Bye, Kavi' or 'Kavi, exit' always stop. Plain 'exit' only while Kavi is awake."""
    words = re.findall(r"[a-z]+", text.lower())
    rest = [w for w in words if w not in WAKE_WORDS]
    return " ".join(rest) in STOP_PHRASES and (awake or len(rest) < len(words))


def run_tool(call) -> str:
    """Run one tool. A failure is reported to the model instead of crashing Kavi."""
    fn = TOOLS_IMPL.get(call.function.name)
    if not fn:
        return "Unknown tool."
    try:
        return fn(**json.loads(call.function.arguments or "{}"))
    except Exception as e:
        print(f"  [{call.function.name}] error: {e}")
        return f"The tool failed ({type(e).__name__})."


def trim_history(messages):
    """Keep the system prompt and the last KEEP_TURNS commands, cutting only at a user message."""
    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m["role"] == "user"]
    if len(users) > KEEP_TURNS:
        del messages[1:users[-KEEP_TURNS]]


def ask_llm(messages, text) -> str:
    """Let the model chain tools, e.g. open Chrome, then click the Job profile."""
    trim_history(messages)
    start = len(messages)
    messages.append({"role": "user", "content": text})
    try:
        return _tool_loop(messages)
    except AuthenticationError:
        del messages[start:]
        return "My API key is invalid or expired. Please update it in the env file."
    except Exception as e:
        del messages[start:]  # a half-finished turn would break every later request
        print(f"  (LLM error: {e})")
        return "Sorry, I couldn't reach the language model."


def _tool_loop(messages) -> str:
    for _ in range(6):  # max 6 tool rounds per command
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS_SCHEMA)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content or ""
        for call in msg.tool_calls:
            result = run_tool(call)
            print(f"  [{call.function.name}] {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "That took too many steps, I stopped."


def main():
    global WHISPER, THRESHOLD, OWN_WINDOW
    OWN_WINDOW = _active_window_region()  # keep Kavi's terminal focused while it starts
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

        awake = time.time() < awake_until
        if is_stop(text, awake):
            speak("Bye Raju.")
            break

        if awake:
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
        speak(ask_llm(messages, command))
        awake_until = time.time() + AWAKE_SECONDS


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nKavi stopped.")