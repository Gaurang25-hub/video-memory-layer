"""Probability-based memory layer: follow one object's presence through a track and write a short note."""

import copy
import math
from typing import Optional

import numpy as np

# Hand-set values (Table 4 of the report). development.py learns r_mid, r_edge and u.
P = dict(
    min_area_frac=0.0005, hidden_cut=0.10, partial_cut=0.5, baseline_frames=5,
    edge_margin=0.05, edge_band=0.10,
    r_mid=0.02, r_edge=0.5, u=0.05, eps=0.0,
    sigma_frac=0.02, size_frac=0.005, meas_frac=0.01, gate=5.99,
    color_k=8.0, color_h0=0.6, w=0.5, tau=0.5, rho=0.1, kappa=0.02,
    hist_min_vis=0.3, note_threshold=0.35,
)


def seen_and_visible(track: dict, p: dict = P) -> tuple[list, list]:
    """Per frame: is the object seen, and what fraction of its recent size is visible."""
    min_area = p["min_area_frac"] * track["W"] * track["H"]
    seen, vis, kept = [], [], []
    for fr in track["frames"]:
        ratio = 0.0
        if fr["logit"] > 0 and fr["area"] >= min_area:
            base = float(np.median(kept[-p["baseline_frames"]:])) if kept else fr["area"]
            ratio = fr["area"] / base if base > 0 else 1.0
        if ratio < p["hidden_cut"]:
            seen.append(False)
            vis.append(0.0)
        else:
            seen.append(True)
            vis.append(min(ratio, 1.0))
            kept.append(fr["area"])
    return seen, vis


def runs(flags: list, value: bool = True) -> list:
    """Stretches of frames in a row where flags == value, as (first, last) pairs."""
    out, start = [], None
    for t, f in enumerate(list(flags) + [not value]):
        if f == value and start is None:
            start = t
        elif f != value and start is not None:
            out.append((start, t - 1))
            start = None
    return out


def box_xywh(b: list) -> np.ndarray:
    """[x1, y1, x2, y2] -> centre x, centre y, width, height."""
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]], float)


def touches_border(z: np.ndarray, W: int, H: int, p: dict = P) -> bool:
    """True if any side of the box is within the edge margin of the frame border."""
    x, y, w, h = z
    mx, my = p["edge_margin"] * W, p["edge_margin"] * H
    return x - w / 2 <= mx or y - h / 2 <= my or x + w / 2 >= W - mx or y + h / 2 >= H - my


def in_edge_band(z: np.ndarray, W: int, H: int, p: dict = P) -> bool:
    """True if the box centre lies in the band along the frame border."""
    bx, by = p["edge_band"] * W, p["edge_band"] * H
    return z[0] <= bx or z[0] >= W - bx or z[1] <= by or z[1] >= H - by


def which_edge(z: np.ndarray, W: int, H: int) -> str:
    """Name of the nearest frame border."""
    x, y, w, h = z
    d = {"left": x - w / 2, "right": W - (x + w / 2), "top": y - h / 2, "bottom": H - (y + h / 2)}
    return min(d, key=d.get)


def colour_overlap(h1: list, h2: list) -> float:
    """Histogram overlap averaged over hue, saturation and brightness: 1 = identical, 0 = nothing shared."""
    return float(np.mean([np.minimum(np.array(a), np.array(b)).sum() for a, b in zip(h1, h2)]))


class Kalman:
    """Constant-velocity Kalman filter on the box (x, y, w, h) and its speeds."""

    def __init__(self, z0: np.ndarray, W: int, H: int, p: dict = P) -> None:
        diag = math.hypot(W, H)
        r2 = (p["meas_frac"] * diag) ** 2
        sc = p.get("speed0_scale", 1.0)
        v_pos, v_size = (0.05 * diag * sc) ** 2, (0.01 * diag * sc) ** 2
        s_pos, s_size = (p["sigma_frac"] * diag) ** 2, (p["size_frac"] * diag) ** 2
        G = np.vstack([0.5 * np.eye(4), np.eye(4)])
        self.s = np.concatenate([z0, np.zeros(4)])
        self.R = np.eye(4) * r2
        self.Pm = np.diag([r2] * 4 + [v_pos, v_pos, v_size, v_size])
        self.F = np.block([[np.eye(4), np.eye(4)], [np.zeros((4, 4)), np.eye(4)]])
        self.Q = G @ np.diag([s_pos, s_pos, s_size, s_size]) @ G.T
        self.Hm = np.hstack([np.eye(4), np.zeros((4, 4))])

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        """One step ahead: the predicted box and its covariance."""
        self.s = self.F @ self.s
        self.Pm = self.F @ self.Pm @ self.F.T + self.Q
        return self.Hm @ self.s, self.Hm @ self.Pm @ self.Hm.T + self.R

    def update(self, z: np.ndarray) -> None:
        """Correct the state with a measured box."""
        S = self.Hm @ self.Pm @ self.Hm.T + self.R
        K = self.Pm @ self.Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ (z - self.Hm @ self.s)
        self.Pm = (np.eye(8) - K @ self.Hm) @ self.Pm

    def copy(self) -> "Kalman":
        k = Kalman.__new__(Kalman)
        k.__dict__ = {a: (v.copy() if isinstance(v, np.ndarray) else v) for a, v in self.__dict__.items()}
        return k


def gauss_centre(z: np.ndarray, zhat: np.ndarray, S: np.ndarray) -> tuple[float, float]:
    """Squared distance and Gaussian density of the box centre around the Kalman prediction."""
    d = z[:2] - zhat[:2]
    S2 = S[:2, :2]
    d2 = float(d @ np.linalg.solve(S2, d))
    return d2, math.exp(-d2 / 2) / (2 * math.pi * math.sqrt(np.linalg.det(S2)))


def identity_test(
    z: np.ndarray, zhat: np.ndarray, S: np.ndarray, alpha: float, r: float,
    old_hist: list, new_hist: list, W: int, H: int, p: dict = P,
) -> dict:
    """Is the object seen after a gap the same one? Position, colour and the prior (Equation 2)."""
    g_other = 1.0 / (W * H)
    g_edge = 1.0 / ((1 - (1 - 2 * p["edge_band"]) ** 2) * W * H)
    d2, dens = gauss_centre(z, zhat, S)
    at_edge = bool(touches_border(z, W, H, p) or in_edge_band(z, W, H, p))
    N = dens * (d2 <= p["gate"]) + p["kappa"] * g_other
    G = g_edge * at_edge
    stayed = alpha * (1 - r) * N
    came_back = (1 - alpha) * p["u"] * G
    prior = alpha * (1 - r) + (1 - alpha) * p["u"]
    ratio = ((stayed + came_back) / prior if prior > 0 else 0.0) / g_other
    if p.get("no_position"):
        ratio = 1.0
    if old_hist and new_hist:
        ratio *= math.exp(p["color_k"] * (colour_overlap(old_hist, new_hist) - p["color_h0"])) ** p["w"]
    other = (1 - prior) * p["rho"]
    p_same = float(prior * ratio / (prior * ratio + other)) if prior > 0 else 0.0
    return {
        "p_same": p_same, "near_prediction": bool(d2 <= p["gate"]),
        "at_edge": at_edge, "edge": which_edge(z, W, H), "N": N, "G": G, "r": r,
    }


def backward_pass(alphas: list, r: float, closed: Optional[dict], p: dict = P) -> list:
    """Revise the beliefs inside a gap once we know how the gap ended (Equation 3)."""
    if p.get("no_backward"):
        return list(alphas)
    if closed:
        bH, bO = (1 - closed["r"]) * closed["N"], p["u"] * closed["G"]
    else:
        bH = bO = 1.0
    smooth = [0.0] * len(alphas)
    for i in range(len(alphas) - 1, -1, -1):
        tot = bH + bO
        if tot > 0:
            bH, bO = bH / tot, bO / tot
        den = alphas[i] * bH + (1 - alphas[i]) * bO
        smooth[i] = alphas[i] * bH / den if den > 0 else alphas[i]
        if i > 0:
            bH, bO = (1 - r) * bH + r * bO, p["u"] * bH + (1 - p["u"]) * bO
    return smooth


def run_memory(track: dict, p: dict = P) -> dict:
    """Forward pass, identity test and backward pass over one track; returns what the note needs."""
    W, H = track["W"], track["H"]
    frames = track["frames"]
    T = len(frames)
    seen, vis = seen_and_visible(track, p)
    boxes = [box_xywh(fr["box"]) if s else None for fr, s in zip(frames, seen)]
    hists = [fr["hist"] for fr in frames]
    segs = runs(seen, True)
    mem = {"T": T, "segments": [], "gaps": [], "partial": [], "first_seen": None}
    if not segs:
        return mem

    def mean_hist(a: int, b: int) -> Optional[list]:
        hs = [hists[t] for t in range(a, b + 1) if seen[t] and vis[t] >= p["hist_min_vis"] and hists[t]]
        return [np.mean([h[c] for h in hs], axis=0).tolist() for c in range(3)] if hs else None

    def measure(kf: Kalman, t: int) -> None:
        # A partly hidden outline covers only the visible slice, so its box is not used.
        if vis[t] >= p["partial_cut"]:
            kf.update(boxes[t])

    first, last = segs[0]
    at_edge = bool(touches_border(boxes[first], W, H, p))
    mem["first_seen"] = {"frame": first, "at_edge": at_edge, "edge": which_edge(boxes[first], W, H)}
    kf = Kalman(boxes[first], W, H, p)
    for t in range(first + 1, last + 1):
        kf.predict()
        measure(kf, t)
    mem["segments"].append({"first": first, "last": last, "same": True, "p_same": 1.0})
    anchor_last, anchor_hist = last, mean_hist(first, last)

    j = 1
    while anchor_last + 1 < T:
        n = anchor_last + 1
        exit_box = boxes[anchor_last]
        r = p["r_edge"] if touches_border(exit_box, W, H, p) else p["r_mid"]
        k = kf.copy()
        alpha, alphas, closed = 1.0, [], None
        t = n
        while t < T:
            zhat, S = k.predict()
            cand = next((sg for sg in segs[j:] if sg[0] == t), None)
            if cand is None:
                # Forward pass (Equation 1); c = 1 because there is no depth model.
                c = 1.0
                q = c + (1 - c) * p["eps"]
                abar = alpha * (1 - r) + (1 - alpha) * p["u"]
                alpha = q * abar / (q * abar + (1 - abar))
                alphas.append(alpha)
                t += 1
                continue
            new_hist = hists[t] if vis[t] >= p["hist_min_vis"] else None
            test = identity_test(boxes[t], zhat, S, alpha, r, anchor_hist, new_hist, W, H, p)
            if test["p_same"] > p["tau"]:
                closed = test | {"frame": t, "p_same": round(test["p_same"], 3)}
                break
            # A look-alike: the gap stays open and its frames count as not seen.
            mem["segments"].append({"first": cand[0], "last": cand[1], "same": False})
            j = segs.index(cand) + 1
            for tt in range(cand[0], cand[1] + 1):
                if tt > t:
                    k.predict()
                alpha = alpha * (1 - r) + (1 - alpha) * p["u"]
                alphas.append(alpha)
            t = cand[1] + 1

        smooth = backward_pass(alphas, r, closed, p)
        mem["gaps"].append({
            "first": n, "last": n + len(alphas) - 1, "closed_by": closed,
            "exit_edge": bool(touches_border(exit_box, W, H, p)), "exit_side": which_edge(exit_box, W, H),
            "p_here_mean": round(float(np.mean(smooth)), 3) if smooth else None,
        })
        if not closed:
            break

        j = segs.index(cand) + 1
        kf = k
        measure(kf, cand[0])
        for tt in range(cand[0] + 1, cand[1] + 1):
            kf.predict()
            measure(kf, tt)
        mem["segments"].append({"first": cand[0], "last": cand[1], "same": True, "p_same": closed["p_same"]})
        anchor_last, anchor_hist = cand[1], mean_hist(cand[0], cand[1]) or anchor_hist

    part = [s and v < p["partial_cut"] for s, v in zip(seen, vis)]
    mem["partial"] = [
        (a, b, round(float(np.mean(vis[a:b + 1])), 2)) for a, b in runs(part, True) if b - a + 1 >= p.get("min_run", 1)
    ]
    return mem


def compose_note(mem: dict, name: str, header: str, span, point) -> str:
    """Plain lines about the object; span(a, b) words a stretch of frames and point(t) one moment."""

    def place(at_edge: bool, edge: str, near: Optional[bool] = None) -> str:
        if at_edge:
            return f"at the {edge} edge of the view"
        if near is None:
            return "away from the edges of the view"
        return "near where it was expected" if near else "away from where it was expected"

    lines = [header]
    fs = mem["first_seen"]
    if fs["frame"] > 0:
        where = place(fs["at_edge"], fs["edge"])
        lines.append(f"- Not seen {span(0, fs['frame'] - 1)}; first seen {point(fs['frame'])}, {where}.")
    hidden = left = back = 0
    others, gi = [], 0
    for sg in mem["segments"]:
        if not sg["same"]:
            others.append(sg)
            continue
        if sg is mem["segments"][0]:
            lines.append(f"- Seen {span(sg['first'], sg['last'])}.")
        else:
            c = mem["gaps"][gi - 1]["closed_by"]
            where = place(c["at_edge"], c["edge"], c["near_prediction"])
            lines.append(
                f"- Seen again {span(sg['first'], sg['last'])}, {where}; "
                f"the same {name} (probability {sg['p_same']:.2f})."
            )
            back += 1
        if gi < len(mem["gaps"]) and mem["gaps"][gi]["first"] == sg["last"] + 1:
            g = mem["gaps"][gi]
            gi += 1
            ph = g["p_here_mean"]
            end = "" if g["closed_by"] else " It did not come back before the end of the video."
            start = f"- Not seen {span(g['first'], g['last'])}: it disappeared {place(g['exit_edge'], g['exit_side'])}, "
            if ph >= 0.5:
                hidden += 1
                lines.append(f"{start}probably fully hidden behind something the whole time (probability {ph:.2f}).{end}")
            else:
                left += 1
                lines.append(f"{start}probably left the view (probability {1 - ph:.2f}).{end}")
    for o in others:
        lines.append(f"- A different {name} (not the same one) is seen {span(o['first'], o['last'])}.")
    if not mem["gaps"]:
        lines.append("- Never lost: no gap after it was first seen.")
    for a, b, v in mem["partial"]:
        lines.append(f"- Partly hidden {span(a, b)} (about {round(100 * v)}% visible).")
    lines.append(
        f"Summary: fully hidden {hidden} time(s), left the view {left} time(s), "
        f"came back into view {back} time(s), partly hidden {len(mem['partial'])} time(s); "
        f"distinct {name}s seen: {1 + len(others)}."
    )
    return "\n".join(lines)


def write_note(track: dict, p: dict = P) -> Optional[str]:
    """Arm 2's note, from the 32 frames; None when the detector failed."""
    if track.get("status") != "ok" or track.get("start_score", 0) < p["note_threshold"]:
        return None
    mem = run_memory(track, p)
    if not mem["segments"]:
        return None
    name, T = track["label"], mem["T"]
    times = track.get("times") or []
    step = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None
    spacing = f", about {step:.1f} s apart, so a hide shorter than that can fall between frames" if step else ""
    header = (
        f"Memory note about the {name}, from a tracker that followed it through the {T} frames above "
        f"(frame 1 = first image, frame {T} = last image{spacing}):"
    )

    def span(a: int, b: int) -> str:
        return f"in frame {a + 1}" if a == b else f"in frames {a + 1}-{b + 1}"

    return compose_note(mem, name, header, span, lambda t: f"in frame {t + 1}")


def dense_params(track: dict, p: dict = P) -> dict:
    """The same settings, scaled from the 32-frame spacing to this track's k times denser spacing."""
    t = track["times"]
    span = (t[-1] - t[0]) if len(t) > 1 else 0.0
    k = max(1.0, (span / 31) / (span / (len(t) - 1))) if span > 0 else 1.0
    q = dict(p)
    for key in ("r_mid", "r_edge", "u"):
        q[key] = 1 - (1 - p[key]) ** (1 / k)
    q["sigma_frac"] = p["sigma_frac"] / k
    q["size_frac"] = p["size_frac"] / k
    q["speed0_scale"] = 1 / k
    q["baseline_frames"] = 10
    q["min_run"] = 2
    q["k"] = round(k, 2)
    return q


def clean_track(track: dict, p: dict) -> dict:
    """TOC-Bench's 2-frame minimum: fill 1-frame gaps (flicker) and drop 1-frame returns inside a gap."""
    t2 = copy.deepcopy(track)
    fr = t2["frames"]
    seen, _ = seen_and_visible(t2, p)
    for a, b in runs(seen, False):
        if a > 0 and b - a + 1 < p["min_run"]:
            for t in range(a, b + 1):
                fr[t] = dict(fr[a - 1])
    seen, _ = seen_and_visible(t2, p)
    for i, (a, b) in enumerate(runs(seen, True)):
        if 0 < i and b - a + 1 < p["min_run"] and b < len(fr) - 1:
            for t in range(a, b + 1):
                fr[t] = {"logit": -5.0, "area": 0, "box": None, "hist": None}
    return t2


def write_note_dense(track: dict, p: dict = P) -> Optional[str]:
    """Arm 3's note, from the dense track: written in seconds and tied to the 32 frames Qwen sees."""
    if track.get("status") != "ok" or track.get("start_score", 0) < p["note_threshold"]:
        return None
    q = dense_params(track, p)
    mem = run_memory(clean_track(track, q), q)
    if not mem["segments"]:
        return None
    name, times, pos32 = track["label"], track["times"], track["qwen_pos"]
    rate = (len(times) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else 0
    header = (
        f"Memory note about the {name}, from a tracker that followed it through the whole video, about {rate:.0f} "
        f"frames per second ({len(times)} frames; the 32 frames above are a subset). Times are in seconds:"
    )

    def span(a: int, b: int) -> str:
        when = f"at {times[a]:.1f} s" if a == b else f"from {times[a]:.1f} to {times[b]:.1f} s"
        inside = [i + 1 for i, pos in enumerate(pos32) if a <= pos <= b]
        if inside:
            shown = f"frame {inside[0]}" if len(inside) == 1 else f"frames {inside[0]}-{inside[-1]}"
            return f"{when} ({shown} above)"
        before = max([i + 1 for i, pos in enumerate(pos32) if pos < a], default=None)
        if before is None:
            return f"{when} (before frame 1 above)"
        if before == len(pos32):
            return f"{when} (after frame {before} above)"
        return f"{when} (between frames {before} and {before + 1} above, so not shown in them)"

    return compose_note(mem, name, header, span, lambda t: f"at {times[t]:.1f} s")
