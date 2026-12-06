#!/usr/bin/env python3
"""Fully automated YouTube-to-Shorts clipper with zero-API fallback.

1. Picks a video from --video-url, target_url.txt, or yt-dlp search (topics.txt),
   skipping IDs already recorded in posted.json.
2. Transcribes audio with faster-whisper.
3. Selects top 3 viral 35-50s segments via gemini-2.5-flash (fallback
   Qwen/Qwen2.5-VL-7B-Instruct if HF_TOKEN is set), or local audio-peak +
   speech-density scoring when GEMINI_API_KEY is missing/empty.
4. Renders 1080x1920 9:16 MP4 clips with burned-in subtitles and loudnorm,
   then updates posted.json.
"""

import argparse
import array
import json
import math
import os
import re
import subprocess
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET_URL_FILE = ROOT / "target_url.txt"
TOPICS_FILE = ROOT / "topics.txt"
POSTED_FILE = ROOT / "posted.json"
CLIPS_DIR = ROOT / "clips"
INPUT_VIDEO = ROOT / "input_video.mp4"
AUDIO_WAV = ROOT / "audio.wav"


def load_posted_ids() -> list[str]:
    if not POSTED_FILE.exists():
        return []
    try:
        data = json.loads(POSTED_FILE.read_text(encoding="utf-8"))
        return list(data.get("posted_ids", []))
    except (json.JSONDecodeError, OSError):
        return []


def save_posted_id(video_id: str) -> None:
    ids = load_posted_ids()
    if video_id and video_id not in ids:
        ids.append(video_id)
    POSTED_FILE.write_text(json.dumps({"posted_ids": ids}, indent=2) + "\n", encoding="utf-8")


def read_target_url() -> str:
    if not TARGET_URL_FILE.exists():
        return ""
    for line in TARGET_URL_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return ""


def read_topics() -> list[str]:
    if not TOPICS_FILE.exists():
        return ["trending gaming highlights"]
    topics = [
        line.strip()
        for line in TOPICS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return topics or ["trending gaming highlights"]


def pick_video(cli_url: str) -> tuple[str, str]:
    """Return (video_id, video_url) from CLI, target_url.txt, or yt-dlp search."""
    posted = set(load_posted_ids())
    explicit_url = cli_url.strip() or read_target_url()
    if explicit_url:
        res = subprocess.run(
            ["yt-dlp", "--get-id", "--no-warnings", explicit_url],
            capture_output=True,
            text=True,
            check=True,
        )
        vid = res.stdout.strip().splitlines()[0]
        return vid, explicit_url

    for topic in read_topics():
        query = f"ytsearch5:{topic}"
        res = subprocess.run(
            ["yt-dlp", "--dump-json", "--flat-playlist", "--no-warnings", query],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in res.stdout.splitlines():
            if not line.strip():
                continue
            info = json.loads(line)
            vid = info.get("id", "")
            dur = info.get("duration") or 0
            if not vid or vid in posted:
                continue
            if dur and dur < 120:
                continue
            url = info.get("url") or f"https://www.youtube.com/watch?v={vid}"
            if not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={vid}"
            print(f"Auto-selected video: {vid} ({info.get('title', 'unknown')})")
            return vid, url

    raise RuntimeError("No unprocessed long-form YouTube videos found.")


def download_video(url: str) -> None:
    if INPUT_VIDEO.exists():
        INPUT_VIDEO.unlink()
    subprocess.run(
        [
            "yt-dlp",
            "-f",
            "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
            "--merge-output-format",
            "mp4",
            "-o",
            str(INPUT_VIDEO),
            url,
        ],
        check=True,
    )


def extract_audio() -> float:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(INPUT_VIDEO),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(AUDIO_WAV),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with wave.open(str(AUDIO_WAV), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def transcribe_audio() -> list[dict]:
    from faster_whisper import WhisperModel

    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(AUDIO_WAV), vad_filter=True)
    out = []
    for seg in segments:
        out.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
    print(f"Transcribed {len(out)} segments with faster-whisper.")
    return out


def select_with_gemini(segments: list[dict], duration: float) -> list[dict] | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    transcript = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segments[:250])
    prompt = (
        f"Video duration: {duration:.1f}s. Pick the top 3 non-overlapping viral 35-50s segments "
        "from this transcript. Return ONLY a JSON array of objects with keys: start, end, title.\n\n"
        f"{transcript}"
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            clips = json.loads(match.group(0))
            if isinstance(clips, list) and len(clips) >= 1:
                print("Selected viral segments using gemini-2.5-flash.")
                return clips[:3]
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
        print(f"gemini-2.5-flash failed ({exc}); checking HF fallback.")
    return None


def select_with_hf(segments: list[dict], duration: float) -> list[dict] | None:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        return None
    transcript = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segments[:200])
    prompt = (
        f"Video duration: {duration:.1f}s. Pick the top 3 non-overlapping viral 35-50s segments. "
        "Return ONLY a JSON array with keys start, end, title.\n\n" + transcript
    )
    url = "https://api-inference.huggingface.co/models/Qwen/Qwen2.5-VL-7B-Instruct/v1/chat/completions"
    body = json.dumps({
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 500,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {hf_token}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = data["choices"][0]["message"]["content"]
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            clips = json.loads(match.group(0))
            if isinstance(clips, list) and len(clips) >= 1:
                print("Selected viral segments using Qwen/Qwen2.5-VL-7B-Instruct.")
                return clips[:3]
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
        print(f"HF fallback failed ({exc}); using local audio+speech scoring.")
    return None


def select_local_fallback(segments: list[dict], duration: float, window: float = 42.0) -> list[dict]:
    """Score 1s buckets by RMS audio energy + faster-whisper speech density."""
    with wave.open(str(AUDIO_WAV), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = array.array("h", raw)
    total_secs = max(1, int(duration))
    energy = [0.0] * total_secs
    for sec in range(total_secs):
        chunk = samples[sec * sr : (sec + 1) * sr]
        if chunk:
            energy[sec] = math.sqrt(sum(x * x for x in chunk) / len(chunk))
    max_e = max(energy) or 1.0
    energy = [e / max_e for e in energy]

    speech = [0.0] * total_secs
    for seg in segments:
        words = max(1, len(seg["text"].split()))
        for sec in range(max(0, int(seg["start"])), min(total_secs, int(seg["end"]) + 1)):
            speech[sec] += words
    max_s = max(speech) or 1.0
    speech = [s / max_s for s in speech]

    win = int(min(window, max(35, total_secs)))
    candidates = []
    for start in range(0, max(1, total_secs - win + 1), 5):
        score = sum(0.6 * energy[t] + 0.4 * speech[t] for t in range(start, min(total_secs, start + win)))
        candidates.append((score, start, min(duration, start + win)))
    candidates.sort(reverse=True)

    chosen = []
    for _, s, e in candidates:
        if all(e <= cs or s >= ce for cs, ce in chosen):
            chosen.append((float(s), float(e)))
        if len(chosen) == 3:
            break
    if not chosen:
        chosen = [(0.0, min(duration, window))]
    print(f"Selected {len(chosen)} segments using local audio-peak + speech-density scoring.")
    return [{"start": s, "end": e, "title": f"clip_{i+1}"} for i, (s, e) in enumerate(chosen)]


def write_ass(segments: list[dict], clip_start: float, clip_end: float, ass_path: Path) -> None:
    def fmt(t: float) -> str:
        t = max(0.0, t)
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,4,2,2,60,60,260,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for seg in segments:
        if seg["end"] <= clip_start or seg["start"] >= clip_end:
            continue
        s = max(0.0, seg["start"] - clip_start)
        e = min(clip_end - clip_start, seg["end"] - clip_start)
        txt = seg["text"].replace("\n", " ")
        lines.append(f"Dialogue: 0,{fmt(s)},{fmt(e)},Default,,0,0,0,,{txt}\n")
    ass_path.write_text("".join(lines), encoding="utf-8")


def render_clip(idx: int, clip: dict, segments: list[dict]) -> None:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    start = float(clip["start"])
    end = float(clip["end"])
    dur = max(10.0, min(55.0, end - start))
    ass_path = CLIPS_DIR / f"short_{idx}.ass"
    out_mp4 = CLIPS_DIR / f"short_{idx}.mp4"
    write_ass(segments, start, start + dur, ass_path)

    vf = f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,ass={ass_path.as_posix()}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.2f}",
            "-t",
            f"{dur:.2f}",
            "-i",
            str(INPUT_VIDEO),
            "-vf",
            vf,
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    print(f"Rendered {out_mp4.name} ({dur:.1f}s).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-url", default="", help="Optional YouTube URL")
    args = parser.parse_args()

    vid, url = pick_video(args.video_url)
    download_video(url)
    duration = extract_audio()
    segments = transcribe_audio()

    clips = select_with_gemini(segments, duration)
    if not clips:
        clips = select_with_hf(segments, duration)
    if not clips:
        clips = select_local_fallback(segments, duration)

    for idx, clip in enumerate(clips[:3], start=1):
        render_clip(idx, clip, segments)

    save_posted_id(vid)
    print(f"Recorded {vid} in posted.json.")


if __name__ == "__main__":
    main()
