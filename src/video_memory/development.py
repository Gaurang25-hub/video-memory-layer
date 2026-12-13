"""Learn the memory numbers on the development half: u by maximum likelihood, r_mid and r_edge by grid search."""

import json
import math
import random

import numpy as np

from video_memory import memory as M
from video_memory.config import (
    IDENTITY, N_BOOT, R_EDGE, R_MID, R_MID_WIDER, RANDOM_STATE, RESULTS_DIR, SUMMARY_PATH,
)
from video_memory.loading import load_key, load_split, load_tracks, note_accuracy, setup

LO, HI = int(0.025 * N_BOOT), int(0.975 * N_BOOT) - 1


def find_gaps(track: dict, dense: bool = False) -> list:
    """(length, ended?, k) for every gap after the object is first seen; k = dense steps per 32-frame step."""
    p = M.dense_params(track, M.P) if dense else M.P
    seen, _ = M.seen_and_visible(M.clean_track(track, p) if dense else track, p)
    first = next((i for i, s in enumerate(seen) if s), len(seen))
    return [(b - a + 1, first + b + 1 < len(seen), p.get("k", 1.0)) for a, b in M.runs(seen[first:], False)]


def gaps_by_video(arm: str, dev_videos: set) -> dict:
    """Every gap in the development videos of one arm (a video with no gaps stays in)."""
    out = {}
    for tr in map(json.loads, open(RESULTS_DIR / f"{arm}_tracks.jsonl")):
        usable = tr.get("status") == "ok" and tr.get("start_score", 0) >= M.P["note_threshold"]
        if usable and tr["video_id"] in dev_videos:
            out.setdefault(tr["video_id"], []).extend(find_gaps(tr, dense=arm == "arm3"))
    return out


def mle(gaps: list) -> tuple[float, int, int]:
    """u_hat = returns / tries; a gap that never ended has one try fewer (censored)."""
    returns = sum(e for _, e, _ in gaps)
    tries = sum(l for l, _, _ in gaps) - (len(gaps) - returns)
    return returns / tries, returns, tries


def fit_u(gaps: dict) -> dict:
    """Arm 2: closed-form u, Fisher interval and bootstrap over whole videos."""
    u, returns, tries = mle([g for gs in gaps.values() for g in gs])
    se = math.sqrt(u ** 2 * (1 - u) / returns)
    rng, videos = random.Random(RANDOM_STATE), list(gaps)
    boot = sorted(mle([g for v in [rng.choice(videos) for _ in videos] for g in gaps[v]])[0] for _ in range(N_BOOT))
    return {"u_hat": u, "returns": returns, "tries": tries,
            "fisher_ci": [u - 1.96 * se, u + 1.96 * se], "bootstrap_ci": [boot[LO], boot[HI]]}


def fit_u_dense(gaps: dict) -> dict:
    """Arm 3: u per 32-frame step, with u_k = 1 - (1 - u)^(1/k); maximised over a fine grid of u."""
    U = np.arange(1, 2000) / 2000
    A, B = np.zeros(len(gaps)), np.zeros((len(gaps), len(U)))
    for i, gs in enumerate(gaps.values()):
        for l, ended, k in gs:
            A[i] += (l - 1) / k
            if ended:
                B[i] += np.log(1 - (1 - U) ** (1 / k))

    def loglik(c: np.ndarray) -> np.ndarray:
        return np.log(1 - U) * (c @ A) + c @ B

    u = U[np.argmax(loglik(np.ones(len(gaps))))]
    rng, n = np.random.default_rng(RANDOM_STATE), len(gaps)
    boot = np.sort([U[np.argmax(loglik(np.bincount(rng.integers(0, n, n), minlength=n)))] for _ in range(N_BOOT)])
    return {"u_hat": float(u), "bootstrap_ci": [float(boot[LO]), float(boot[HI])]}


def grid_search(arm: str, u: float, dev: list, TRACKS: dict) -> dict:
    """Note accuracy for every (r_mid, r_edge) with u fixed; a tie goes to the pair closest to hand-set."""
    rows = []
    for rm in R_MID:
        for re_ in R_EDGE:
            right = note_accuracy(dict(M.P, r_mid=rm, r_edge=re_, u=u), arm, dev, TRACKS)
            dist = abs(math.log(rm / M.P["r_mid"])) + abs(math.log(re_ / M.P["r_edge"]))
            rows.append((right, -dist, rm, re_))
    print(f"{arm}, u = {u:.4f} (rows r_mid, columns r_edge {R_EDGE}):")
    for rm in R_MID:
        print(f"  r_mid {rm:<6}", " ".join(f"{r[0]:4d}" for r in rows if r[2] == rm))
    right, _, rm, re_ = max(rows)
    print(f"  best: r_mid {rm}, r_edge {re_}, {right}/{len(dev)}")
    print(f"  hand-set r with learned u: {note_accuracy(dict(M.P, u=u), arm, dev, TRACKS)}/{len(dev)}")
    return {"dev_right": right, "r_mid": rm, "r_edge": re_}


def identity_check(learned: dict, dev: list, test: list, TRACKS: dict) -> dict:
    """Also learn the 4 identity numbers, one at a time for two rounds; move only if strictly better."""
    p7 = dict(learned)
    best = note_accuracy(p7, "arm3", dev, TRACKS)
    for _ in range(2):
        for name, values in IDENTITY.items():
            scores = {v: note_accuracy(dict(p7, **{name: v}), "arm3", dev, TRACKS) for v in values}
            v_best = max(values, key=lambda v: (scores[v], v == p7[name]))
            if scores[v_best] > best:
                p7[name], best = v_best, scores[v_best]
    print("3 learned: development", note_accuracy(learned, "arm3", dev, TRACKS),
          "| test", note_accuracy(learned, "arm3", test, TRACKS), "/", len(test))
    print("7 learned: development", best, "| test", note_accuracy(p7, "arm3", test, TRACKS), "/", len(test))
    print("identity setting:", {k: p7[k] for k in IDENTITY})
    return {"identity_setting": {k: p7[k] for k in IDENTITY}, "dev_right_7": best}


def main() -> None:
    setup()
    split = load_split()
    dev_videos = set(split["dev_videos"])

    gaps2, gaps3 = gaps_by_video("arm2", dev_videos), gaps_by_video("arm3", dev_videos)
    for arm, gaps in (("arm2", gaps2), ("arm3", gaps3)):
        flat = [g for gs in gaps.values() for g in gs]
        ended = sum(e for _, e, _ in flat)
        print(f"{arm}: {len(flat)} gaps ({ended} ended, {len(flat) - ended} never ended) from {len(gaps)} videos")
    u2, u3 = fit_u(gaps2), fit_u_dense(gaps3)
    print(f"arm2 u_hat = {u2['returns']}/{u2['tries']} = {u2['u_hat']:.4f} | Fisher {np.round(u2['fisher_ci'], 4)}"
          f" | bootstrap {np.round(u2['bootstrap_ci'], 4)}")
    print(f"arm3 u_hat = {u3['u_hat']:.4f} | bootstrap {np.round(u3['bootstrap_ci'], 4)}")

    key = load_key()
    dev, test = [key[q] for q in split["dev"]], [key[q] for q in split["test"]]
    TRACKS = {arm: load_tracks(arm) for arm in ("arm2", "arm3")}
    for arm in ("arm2", "arm3"):
        print(arm, "hand-set:", note_accuracy(dict(M.P), arm, dev, TRACKS), "/", len(dev))

    best2 = grid_search("arm2", u2["u_hat"], dev, TRACKS)
    best3 = grid_search("arm3", u3["u_hat"], dev, TRACKS)
    print("arm3, wider r_mid:")
    for rm in R_MID_WIDER:
        p = dict(M.P, r_mid=rm, u=u3["u_hat"])
        print(f"  r_mid {rm:<6}", " ".join(f"{note_accuracy(dict(p, r_edge=e), 'arm3', dev, TRACKS):4d}" for e in R_EDGE))

    learned3 = dict(M.P, r_mid=best3["r_mid"], r_edge=best3["r_edge"], u=u3["u_hat"])
    fit_all = identity_check(learned3, dev, test, TRACKS)

    summary = {
        "split": {"seed": RANDOM_STATE, "dev_questions": len(split["dev"]), "test_questions": len(split["test"]),
                  "dev_videos": len(split["dev_videos"]), "test_videos": len(split["test_videos"])},
        "u_arm2": u2, "u_arm3": u3, "best_arm2": best2, "best_arm3": best3, "fit_all_arm3": fit_all,
    }
    json.dump(summary, open(SUMMARY_PATH, "w"), indent=1, default=float)
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
