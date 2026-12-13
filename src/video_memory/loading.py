"""Shared loading for the CPU steps: the split, the answer key, the saved tracks and note accuracy."""

import json
import subprocess

from video_memory import memory as M
from video_memory import score as S
from video_memory.config import ANSWER_KEY_PATH, RESULTS_DIR, SPLIT_PATH, TOC_BENCH_REPO


def setup() -> None:
    """Connect Google Drive when in Colab, and fetch the TOC-Bench answer key if it is missing."""
    try:
        from google.colab import drive

        drive.mount("/content/drive")
    except Exception:
        pass
    if not ANSWER_KEY_PATH.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", TOC_BENCH_REPO, str(ANSWER_KEY_PATH.parent)], check=False)


def load_split() -> dict:
    """The development and test halves (question ids and video ids)."""
    return json.load(open(SPLIT_PATH))


def load_key() -> dict:
    """qa_id -> the benchmark item."""
    return S.load_key(str(ANSWER_KEY_PATH))


def load_tracks(arm: str) -> tuple[dict, dict]:
    """The saved tracks of one arm, and which track each question uses."""
    tracks = {t["key"]: t for t in map(json.loads, open(RESULTS_DIR / f"{arm}_tracks.jsonl"))}
    qkey = {n["qa_id"]: n["key"] for n in map(json.loads, open(RESULTS_DIR / f"{arm}_notes.jsonl"))}
    return tracks, qkey


def notes_for(p: dict, arm: str, items: list, TRACKS: dict) -> dict:
    """The note each question gets when the memory layer runs with the numbers p."""
    tracks, qkey = TRACKS[arm]
    write = M.write_note_dense if arm == "arm3" else M.write_note
    cache, notes = {}, {}
    for it in items:
        k = qkey[it["qa_id"]]
        if k not in cache:
            cache[k] = write(tracks[k], p) if k in tracks else None
        notes[it["qa_id"]] = cache[k]
    return notes


def note_accuracy(p: dict, arm: str, items: list, TRACKS: dict) -> int:
    """How many questions the notes answer right when read literally."""
    return sum(S.score(items, notes_for(p, arm, items, TRACKS)).values())
