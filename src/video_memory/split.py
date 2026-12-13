"""Split the 550 questions into a development half and a test half, by video, with the question types balanced."""

import json
import random
from collections import Counter, defaultdict

import pandas as pd

from video_memory.config import RANDOM_STATE, RESULTS_DIR, SPLIT_PATH
from video_memory.loading import setup


def main() -> None:
    setup()

    df = pd.read_json(RESULTS_DIR / "arm2.jsonl", lines=True)[["qa_id", "video_id", "dim"]]
    print(len(df), "questions,", df["video_id"].nunique(), "videos")

    by_video = defaultdict(list)
    for row in df.itertuples():
        by_video[row.video_id].append(row.dim)
    videos = sorted(by_video)
    random.Random(RANDOM_STATE).shuffle(videos)

    # Each whole video goes to the half that keeps the four question types closest to 50/50.
    target = Counter(df["dim"])
    halves = {"dev": Counter(), "test": Counter()}
    assign = {}
    for v in videos:
        add = Counter(by_video[v])

        def cost(h: str) -> float:
            other = "test" if h == "dev" else "dev"
            return sum(
                ((halves[h][d] + add[d] - n / 2) ** 2 + (halves[other][d] - n / 2) ** 2) / n for d, n in target.items()
            )

        h = min(("dev", "test"), key=lambda h: (cost(h), h))
        halves[h] += add
        assign[v] = h
    df["half"] = df["video_id"].map(assign)
    print(pd.crosstab(df["dim"], df["half"], margins=True))

    # Leakage check: all questions of one video stay in the same half, so no video is in both.
    dev_videos = set(df[df.half == "dev"].video_id)
    test_videos = set(df[df.half == "test"].video_id)
    shared_videos = dev_videos & test_videos
    if shared_videos:
        raise ValueError(f"Video leakage detected: {len(shared_videos)} shared videos")

    split = {
        "seed": RANDOM_STATE,
        "dev": list(df[df.half == "dev"].qa_id),
        "test": list(df[df.half == "test"].qa_id),
        "dev_videos": sorted(dev_videos),
        "test_videos": sorted(test_videos),
    }
    json.dump(split, open(SPLIT_PATH, "w"), indent=1)

    print("Dev videos:", len(dev_videos), "| test videos:", len(test_videos))
    print("Shared videos between dev/test:", len(shared_videos))
    print(f"Saved split: {SPLIT_PATH}")


if __name__ == "__main__":
    main()
