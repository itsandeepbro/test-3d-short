#!/usr/bin/env python3
"""Generate a 45-second narration script, edge-tts voiceover + timestamps,
and sync shots.json and src/videos/bridge/toon.ts for the 3D Remotion Short."""

import asyncio
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHOTS_PATH = ROOT / "shots.json"
TOON_PATH = ROOT / "src" / "videos" / "bridge" / "toon.ts"
VOICE_PATH = ROOT / "voice.mp3"
FPS = 30
VOICE_NAME = "en-US-ChristopherNeural"

FALLBACK_TITLE = "The 2,000-Year-Old Computer Found Underwater"
FALLBACK_SCRIPT = (
    "In nineteen-oh-one, sponge divers off a tiny Greek island pulled a lump of "
    "corroded bronze from a Roman shipwreck. At first, nobody cared. It looked "
    "like a worthless rock. Then, it split open, revealing thirty interlocking "
    "bronze gears cut with impossible precision. Scientists realized this wasn't "
    "jewelry or art. It was the Antikythera Mechanism, a two-thousand-year-old "
    "analog computer. By turning a single hand crank, ancient Greeks could "
    "predict solar eclipses, track the moon's irregular orbit, and even count "
    "down to the Olympic Games decades in advance. Nothing this complex would "
    "be built again for over a thousand years. How did ancient engineers master "
    "differential gearing centuries before clocks existed, and why did the "
    "secret vanish beneath the sea?"
)


def generate_script() -> tuple[str, str]:
    """Generate a ~45s high-retention historical mystery script via Gemini if GEMINI_API_KEY is set."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY not set; using built-in fallback narration script.")
        return FALLBACK_TITLE, FALLBACK_SCRIPT

    prompt = (
        "Write a single-paragraph, high-retention 45-second YouTube Shorts narration script "
        "(135 to 150 words, plain spoken English, no stage directions, no markdown, no labels) "
        "about a mysterious true historical object (for example, the Antikythera Mechanism, "
        "the Phaistos Disc, or the Baghdad Battery). Start with an immediate hook."
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        text = re.sub(r"\s+", " ", text)
        if len(text.split()) >= 80:
            print("Generated narration script using Gemini API.")
            return "Mysterious Historical Object", text
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as exc:
        print(f"Gemini API failed ({exc}); using built-in fallback narration script.")

    return FALLBACK_TITLE, FALLBACK_SCRIPT


async def synthesize_voice(script: str, out_mp3: Path) -> list[dict]:
    """Generate voice.mp3 and word/sentence timestamps using edge-tts."""
    import edge_tts

    communicate = edge_tts.Communicate(script, VOICE_NAME, boundary="WordBoundary")
    timestamps: list[dict] = []
    audio_chunks: list[bytes] = []

    async for chunk in communicate.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_chunks.append(chunk["data"])
        elif ctype in ("WordBoundary", "SentenceBoundary"):
            offset_s = chunk["offset"] / 10_000_000.0
            dur_s = chunk["duration"] / 10_000_000.0
            timestamps.append(
                {
                    "text": chunk.get("text", ""),
                    "start": round(offset_s, 3),
                    "end": round(offset_s + dur_s, 3),
                    "start_frame": int(round(offset_s * FPS)),
                    "end_frame": int(round((offset_s + dur_s) * FPS)),
                }
            )

    out_mp3.write_bytes(b"".join(audio_chunks))
    print(f"Wrote {out_mp3.name} ({out_mp3.stat().st_size} bytes, {len(timestamps)} timestamps).")
    return timestamps


def probe_duration(mp3_path: Path, timestamps: list[dict]) -> float:
    """Measure exact audio duration using ffprobe, falling back to timestamps."""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp3_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        dur = float(res.stdout.strip())
        if dur > 1.0:
            return round(dur, 3)
    except (subprocess.SubprocessError, ValueError, FileNotFoundError):
        pass

    if timestamps:
        return round(timestamps[-1]["end"] + 0.35, 3)
    return 45.0


def build_shots(total_frames: int) -> list[dict]:
    """Scale the 15-shot story structure cleanly to total_frames."""
    template = [
        (1, 0, 130, "day", "march", False),
        (2, 130, 283, "day", "march", True),
        (3, 283, 444, "day", "march", False),
        (4, 444, 534, "day", "march", False),
        (5, 534, 643, "day", "march", False),
        (6, 643, 823, "day", "march", False),
        (7, 823, 987, "day", "march", False),
        (8, 987, 1134, "day", "fall", False),
        (9, 1134, 1212, "day", "water", False),
        (10, 1212, 1303, "day", "water", False),
        (11, 1303, 1411, "golden", "none", False),
        (12, 1411, 1620, "golden", "none", False),
        (13, 1620, 1735, "golden", "march", False),
        (14, 1735, 1863, "day", "bank", False),
        (15, 1863, 2025, "day", "tourists", True),
    ]
    orig_total = 2025
    shots = []
    prev_b = 0
    for idx, (sid, orig_a, orig_b, light, crowd, towns) in enumerate(template):
        a = prev_b
        b = total_frames if idx == len(template) - 1 else round(orig_b * total_frames / orig_total)
        b = max(a + 1, b)
        prev_b = b
        entry = {"id": sid, "a": a, "b": b, "light": light, "crowd": crowd}
        if towns:
            entry["towns"] = True
        shots.append(entry)
    return shots


def update_shots_json(title: str, script: str, duration: float, timestamps: list[dict]) -> None:
    total_frames = max(300, int(round(duration * FPS)))
    data = {
        "title": title,
        "narration": script,
        "duration_seconds": duration,
        "fps": FPS,
        "total_frames": total_frames,
        "timestamps": timestamps,
        "shots": build_shots(total_frames),
    }
    SHOTS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {SHOTS_PATH.name}: {duration:.2f}s ({total_frames} frames @ {FPS}fps).")


def update_toon_ts(timestamps: list[dict]) -> None:
    """Update character palette in src/videos/bridge/toon.ts to match the historical mystery theme."""
    if not TOON_PATH.exists():
        print(f"Warning: {TOON_PATH} not found; skipping toon.ts update.")
        return

    src = TOON_PATH.read_text(encoding="utf-8")
    # Use a bronze/deep-teal expedition palette while keeping exact TypeScript types intact
    replacements = {
        r'export const RIFLEMAN: Outfit = \{[^\n]+\};': (
            'export const RIFLEMAN: Outfit = { jacket: "#2c6b6f", pants: "#384148", '
            'boots: INK, hat: "shako", belt: "#efe7d6", buttons: "#d9b45b", rifle: true };'
        ),
        r'export const OFFICER: Outfit = \{[^\n]+\};': (
            'export const OFFICER: Outfit = { ...RIFLEMAN, hat: "shako_tall", '
            'buttons: "#e8c45a", sash: "#b84a39", sword: true, moustache: "#4a3020", '
            'rifle: false, belt: null, build: "stout" };'
        ),
        r'export const KID: Outfit = \{[^\n]+\};': (
            'export const KID: Outfit = { jacket: "#d98236", pants: "#35558c", '
            'boots: "#f4f1ea", hat: "cap", cap: "#c8463a", build: "kid" };'
        ),
        r'export const PARENT: Outfit = \{[^\n]+\};': (
            'export const PARENT: Outfit = { jacket: "#6b54a8", pants: "#3b3f52", '
            'boots: "#5a3b2a", hat: "hair", hair: "#5a3b2a" };'
        ),
    }
    for pattern, repl in replacements.items():
        src, n = re.subn(pattern, repl, src, count=1)
        if n == 0:
            print(f"Note: pattern not matched in toon.ts: {pattern}")

    # Record narration sync metadata as a clean header comment
    sync_tag = f"// Synced by generate_test_short.py ({len(timestamps)} timestamps)"
    if "// Synced by generate_test_short.py" in src:
        src = re.sub(r"// Synced by generate_test_short\.py[^\n]*", sync_tag, src, count=1)
    else:
        src = sync_tag + "\n" + src

    TOON_PATH.write_text(src, encoding="utf-8")
    print(f"Updated {TOON_PATH.relative_to(ROOT)} character outfits & sync metadata.")


def main() -> None:
    title, script = generate_script()
    timestamps = asyncio.run(synthesize_voice(script, VOICE_PATH))
    duration = probe_duration(VOICE_PATH, timestamps)
    update_shots_json(title, script, duration, timestamps)
    update_toon_ts(timestamps)


if __name__ == "__main__":
    main()
