"""Error analysis of Arm 4 on the test half: where did each wrong answer break first? Reads saved files only."""

import json
from collections import Counter, defaultdict

from video_memory import memory as M
from video_memory import score as S
from video_memory.config import ARM4_PATH, ERROR_ANALYSIS_PATH, FITTED_NOTES_PATH
from video_memory.loading import load_key, load_split, load_tracks, setup

NUM = {"2": 2, "3": 3, "4": 4, "5 or more": 5}
BIN = [(i + 0.5) * 25.6 for i in range(10)]
CAUSES = (
    "WRONG, SAM 2 never lost the object",
    "WRONG, SAM 2 lost it but the note is wrong or silent",
    "WRONG, note right but Qwen did not follow",
)
BLACK_CLOTH_VIDEO = "perception_test_video_5614"  # the example in Section 6 of the report


def blame(x: dict) -> str:
    """The first place where an answer broke."""
    if x["qwen_right"]:
        return "RIGHT, note right too" if x["note_right"] else "RIGHT, without the note being right"
    if x["note"] is None:
        return "WRONG, no note (detector failed)"
    if x["note_right"]:
        return "WRONG, note right but Qwen did not follow"
    if x["never_lost"]:
        return "WRONG, SAM 2 never lost the object"
    return "WRONG, SAM 2 lost it but the note is wrong or silent"


def side(a: int, g: int) -> str:
    return "exact" if a == g else "too low" if a < g else "too high"


def feats(track) -> tuple:
    """Brightness, size (share of the frame) and how long the object was seen before it first hid."""
    if not track or not track.get("frames"):
        return None, None, None
    p = M.dense_params(track, M.P)
    t = M.clean_track(track, p)
    seen, _ = M.seen_and_visible(t, p)
    W, H = t["W"], t["H"]
    b = [sum(c * w for c, w in zip(BIN, f["hist"][2])) for f, s in zip(t["frames"], seen) if s and f.get("hist")]
    a = [f["area"] / (W * H) for f, s in zip(t["frames"], seen) if s]
    first = next((i for i, s in enumerate(seen) if s), None)
    if first is None:
        return None, None, None
    i = first
    while i < len(seen) and seen[i]:
        i += 1
    before = (i - first) / p["k"] if i < len(seen) else None
    return (sum(b) / len(b) if b else None), (sum(a) / len(a) if a else None), before


def runs(flags) -> list:
    """Stretches of frames in a row where the flag is true."""
    out, a = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and a is None:
            a = i
        if not f and a is not None:
            out.append((a, i - 1))
            a = None
    return out


def black_cloth_check(tracks: dict) -> None:
    """How many dips does the dense track of the black cloth show, and how many does the note count?"""
    tr = next((t for t in tracks.values() if t["video_id"] == BLACK_CLOTH_VIDEO and "cloth" in t["label"]), None)
    if not tr:
        return
    q = M.dense_params(tr)
    seen, vis = M.seen_and_visible(tr, q)
    t = tr["times"]
    deep = runs([(not s) or v < 0.5 for s, v in zip(seen, vis)])
    shallow = runs([s and 0.5 <= v < 0.8 for s, v in zip(seen, vis)])
    print(len(t), "frames over", round(t[-1], 1), "s")
    print("dips below 50% visible (start in s, frames):", [(round(t[a], 1), b - a + 1) for a, b in deep])
    print("shallow dips, 50-80% visible (start in s, frames):", [(round(t[a], 1), b - a + 1) for a, b in shallow])
    note = M.write_note_dense(tr)
    print(note[note.index("Summary"):])


def main() -> None:
    setup()
    split = load_split()
    key = load_key()
    test = [key[q] for q in split["test"]]
    notes4 = json.load(open(FITTED_NOTES_PATH))["fitted_notes"]
    qwen4 = {json.loads(l)["qa_id"]: json.loads(l) for l in open(ARM4_PATH)}
    tracks, qkey = load_tracks("arm3")
    print(len(test), "test questions |", len(qwen4), "Arm 4 answers |",
          sum(n is not None for n in notes4.values()), "notes")

    rows = []
    for it in test:
        q = it["qa_id"]
        note = notes4.get(q)
        r = qwen4[q]
        note_ans = S.note_answer(it, S.read_note(note))
        rows.append({"qa_id": q, "dim": S.dim_of(it), "gold": str(it["correct_answer"]),
                     "qwen_right": bool(r["correct"]), "raw": (r["raw"] or "").strip(), "note": note,
                     "note_ans": note_ans,
                     "note_right": note_ans is not None and note_ans == it["correct_answer"],
                     "never_lost": bool(note and "Never lost" in note)})

    br = Counter(blame(x) for x in rows)
    for k in sorted(br):
        print(f"{br[k]:4d}  {k}")
    print("\nWRONG answers by type and cause:")
    for d in sorted({x["dim"] for x in rows}):
        c = Counter(blame(x) for x in rows if x["dim"] == d and not x["qwen_right"])
        print(f"  {d:22s}", dict(c))

    cnt = [x for x in rows if x["dim"] == "event_count"]
    note_side, qwen_side, copies = Counter(), Counter(), 0
    for x in cnt:
        g = NUM[x["gold"]]
        n = NUM.get(x["note_ans"]) if x["note_ans"] is not None else None
        note_side["note says fewer than 2 (silent)" if n is None else "note " + side(n, g)] += 1
        qv = int(x["raw"]) if x["raw"] in ("0", "1") else NUM.get(x["raw"])
        qwen_side["Qwen unreadable" if qv is None else "Qwen " + side(qv, g)] += 1
        copies += (qv is not None and n is not None and qv == n)
    print("answer key counts:", dict(Counter(x["gold"] for x in cnt)))
    print("note vs key:", dict(note_side))
    print("Qwen vs key:", dict(qwen_side))
    print('Qwen raw "0" or "1":', sum(x["raw"] in ("0", "1") for x in cnt),
          "| Qwen gives exactly the note's count:", copies)

    for x in rows:
        x["bright"], x["size"], x["before"] = feats(tracks.get(qkey[x["qa_id"]]))

    def thirds(field):
        v = sorted(x[field] for x in rows if x[field] is not None)
        lo, hi = v[len(v) // 3], v[2 * len(v) // 3]
        return lambda z: "n/a" if z is None else "low" if z < lo else "middle" if z < hi else "high"

    def show(name, lab):
        g = defaultdict(list)
        for x in rows:
            g[lab(x)].append(x)
        print(name)
        for k, xs in sorted(g.items()):
            print(f"  {k:12s} n={len(xs):3d}  Qwen {100 * sum(x['qwen_right'] for x in xs) / len(xs):5.1f}%  "
                  f"note {100 * sum(x['note_right'] for x in xs) / len(xs):5.1f}%")

    tb, ts = thirds("bright"), thirds("size")
    show("brightness of the object (thirds):", lambda x: tb(x["bright"]))
    show("object size, share of the frame (thirds):", lambda x: ts(x["size"]))
    show("seen before it first hid (32-frame steps):", lambda x: "no note" if x["note"] is None else "never lost"
         if x["before"] is None else "<1" if x["before"] < 1 else "1-4" if x["before"] <= 4 else "5+")

    for cause in CAUSES:
        x = next((x for x in rows if blame(x) == cause and x["note"] and len(x["note"]) < 700), None)
        if x:
            print(f"===== {cause} | {x['dim']} | key {x['gold']} | note says {x['note_ans']} | "
                  f"Qwen said {x['raw'][:30]!r}")
            print(x["note"], "\n")

    json.dump([{k: v for k, v in x.items() if k != "note"} | {"cause": blame(x)} for x in rows],
              open(ERROR_ANALYSIS_PATH, "w"), indent=1, default=str)
    print(f"Saved error analysis: {ERROR_ANALYSIS_PATH}")

    black_cloth_check(tracks)


if __name__ == "__main__":
    main()
