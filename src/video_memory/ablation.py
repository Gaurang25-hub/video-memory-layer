"""Ablation on the test half: switch off one part of the memory layer at a time (notes on the CPU, then Qwen on the GPU)."""

import json
import os
import time

from scipy.stats import binomtest

from video_memory import memory as M
from video_memory import score as S
from video_memory.config import (
    ABLATION_NOTES_PATH,
    ABLATION_QWEN_PATH,
    FITTED_NOTES_PATH,
    LEARNED,
    PIECES,
)
from video_memory.loading import load_key, load_split, load_tracks, notes_for, setup

OFF = ("no colour", "no position check", "no backward look")


def score_notes(test: list, TRACKS: dict) -> dict:
    """Part 1 (CPU): the notes themselves, read literally, for the 32-frame and the dense notes."""
    final = {arm: dict(M.P, **LEARNED[arm]) for arm in ("arm2", "arm3")}
    ablation_notes = {}
    for arm in ("arm2", "arm3"):
        print(f"{arm} (learned numbers), test half, notes right out of {len(test)}:")
        full_notes = notes_for(final[arm], arm, test, TRACKS)
        full_right = S.score(test, full_notes)
        for name, change in PIECES.items():
            notes = full_notes if name == "full" else notes_for(dict(final[arm], **change), arm, test, TRACKS)
            right = full_right if name == "full" else S.score(test, notes)
            changed = [q for q in notes if notes[q] != full_notes[q]]
            fixed = sum(1 for q in right if right[q] and not full_right[q])
            broken = sum(1 for q in right if full_right[q] and not right[q])
            p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
            print(f"  {name:18s} {sum(right.values()):3d} | notes changed {len(changed):3d} | "
                  f"fixed {fixed}, broken {broken}, McNemar p = {p:.2f}")
            ablation_notes[f"{arm}|{name}"] = notes if name == "full" else {q: notes[q] for q in changed}

    # The learned dense notes are what Arm 4 gives to Qwen.
    json.dump({"setting": {k: final["arm3"][k] for k in ("r_mid", "r_edge", "u")},
               "fitted_notes": ablation_notes["arm3|full"]}, open(FITTED_NOTES_PATH, "w"), indent=1)
    json.dump(ablation_notes, open(ABLATION_NOTES_PATH, "w"), indent=1)
    print(f"Saved notes: {FITTED_NOTES_PATH}")
    print(f"Saved notes: {ABLATION_NOTES_PATH}")
    return ablation_notes


def ask_qwen_again(split: dict) -> None:
    """Part 2 (GPU): ask Qwen again, only for the questions whose note changed.

    It uses ask_qwen, frames_of, get_video, extract, sub and OUT4 from the Arm 4 session (arms/arm4_test.py),
    so it runs only there:  %run -i src/video_memory/ablation.py
    """
    import pandas as pd

    abl_notes = json.load(open(ABLATION_NOTES_PATH))
    r4 = {json.loads(l)["qa_id"]: json.loads(l) for l in open(OUT4)}
    by_id = {it["qa_id"]: it for it in sub}

    # Spot check: 5 unchanged questions must give Arm 4's saved answer again.
    changed_any = set().union(*(abl_notes[f"arm3|{p}"] for p in OFF))
    same = [q for q in split["test"] if q not in changed_any and r4[q]["note"]][:5]
    for q in same:
        raw = ask_qwen(by_id[q], frames_of(get_video(by_id[q])), note=r4[q]["note"])
        print(q, "same answer as Arm 4:", raw == r4[q]["raw"])

    done = set()
    if os.path.exists(ABLATION_QWEN_PATH):
        for line in open(ABLATION_QWEN_PATH):
            try:
                x = json.loads(line)
                done.add((x["piece"], x["qa_id"]))
            except json.JSONDecodeError:
                pass
    todo = [(piece, q) for piece in OFF for q in abl_notes[f"arm3|{piece}"] if (piece, q) not in done]
    print(len(done), "already saved,", len(todo), "to run")
    t_stage = time.time()
    for i, (piece, q) in enumerate(todo, 1):
        it, note = by_id[q], abl_notes[f"arm3|{piece}"][q]
        raw = pred = err = None
        try:
            raw = ask_qwen(it, frames_of(get_video(it)), note=note)
            pred = extract(raw, it["format"])
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        gold = str(it["correct_answer"])
        rec = {"piece": piece, "qa_id": q, "dim": it["metadata"]["dim"], "note": note, "raw": raw, "pred": pred,
               "gold": gold, "correct": pred == gold, "error": err}
        with open(ABLATION_QWEN_PATH, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if i % 20 == 0 or i == len(todo):
            per = (time.time() - t_stage) / i
            print(f"  {i}/{len(todo)} done, {per:.1f} s each, about {per * (len(todo) - i) / 60:.0f} min left", flush=True)

    abl = pd.read_json(ABLATION_QWEN_PATH, lines=True)
    full = {q: bool(r["correct"]) for q, r in r4.items()}
    print("full (Arm 4, learned):", sum(full.values()), "/", len(full))
    for piece in OFF:
        a = abl[abl.piece == piece]
        new = dict(full)
        new.update({r.qa_id: bool(r.correct) for r in a.itertuples()})
        fixed = sum(1 for q in full if new[q] and not full[q])
        broken = sum(1 for q in full if full[q] and not new[q])
        p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
        print(f"{piece:18s} {sum(new.values())}/{len(new)} ({100 * sum(new.values()) / len(new):.1f}%) | "
              f"re-asked {len(a)} | fixed {fixed}, broken {broken}, McNemar p = {p:.3f}")


def main() -> None:
    setup()
    split = load_split()
    key = load_key()
    test = [key[q] for q in split["test"]]
    TRACKS = {arm: load_tracks(arm) for arm in ("arm2", "arm3")}

    score_notes(test, TRACKS)

    if "ask_qwen" in globals():  # only inside the Arm 4 session, where Qwen is loaded
        ask_qwen_again(split)
    else:
        print("Part 2 (Qwen) skipped: run this file inside the Arm 4 session to ask Qwen.")


if __name__ == "__main__":
    main()
