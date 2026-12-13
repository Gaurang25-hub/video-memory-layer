"""Read a memory note literally and check its answer against the TOC-Bench answer key (no video model)."""

import ast
import json
import re
from typing import Optional

SUMMARY = re.compile(
    r"Summary: fully hidden (\d+) time\(s\), left the view (\d+) time\(s\), "
    r"came back into view (\d+) time\(s\), partly hidden (\d+) time\(s\); distinct .* seen: (\d+)\."
)
NEGATION = re.compile(r"\b(never|not|doesn't|does not)\b")

# Words in the question -> the fact of the note that answers it.
COUNT_FACT = {
    "fully hidden": "hidden",
    "partly hidden": "partial",
    "come back into view": "back",
    "comes back into view": "back",
}
EXIST_FACT = {
    "fully hidden": "hidden",
    "partly hidden": "partial",
    "leave the frame": "left",
    "come back into view": "back",
    "enter the frame": "late",
    "first show up": "late",
    "disappear for good": "gone_for_good",
}


def load_key(path: str) -> dict:
    """qa_id -> the benchmark item (question, statements, correct answer)."""
    return {it["qa_id"]: it for it in json.load(open(path))["items"]}


def read_note(note: Optional[str]) -> Optional[dict]:
    """The facts a note states: the summary counts, each gap's verdict, a late start, gone for good."""
    m = SUMMARY.search(note) if note else None
    if not m:
        return None
    hidden, left, back, partial, distinct = map(int, m.groups())
    lines = note.split("\n")
    gaps = [
        {"verdict": "blocked" if "probably fully hidden" in line else "left", "returned": "did not come back" not in line}
        for line in lines
        if line.startswith("- Not seen") and ": it disappeared" in line
    ]
    return {
        "hidden": hidden, "left": left, "back": back, "partial": partial, "distinct": distinct, "gaps": gaps,
        "late": any(line.startswith("- Not seen") and "first seen" in line for line in lines),
        "gone_for_good": bool(gaps) and not gaps[-1]["returned"],
    }


def dim_of(item: dict) -> str:
    """The question type: event_count, event_existence, reappear_or_disappear or reappear_identity."""
    m = item["metadata"]
    return (ast.literal_eval(m) if isinstance(m, str) else m)["dim"]


def pick_statement(item: dict, want) -> Optional[str]:
    """The statement (A or B) that matches what the note says; want tests one statement's text."""
    a, b = want(item["statement_A"].lower()), want(item["statement_B"].lower())
    return None if a == b else "A" if a else "B"


def note_answer(item: dict, facts: Optional[dict]) -> Optional[str]:
    """The answer the note gives to this question, or None when the note cannot answer it."""
    if facts is None:
        return None
    q, dim = item["question"].lower(), dim_of(item)
    if dim == "event_count":
        key = next((fact for words, fact in COUNT_FACT.items() if words in q), None)
        if key is None or facts[key] < 2:
            return None
        return "5 or more" if facts[key] >= 5 else str(facts[key])
    if dim == "event_existence":
        key = next((fact for words, fact in EXIST_FACT.items() if words in q), None)
        if key is None:
            return None
        yes = bool(facts[key])
        return pick_statement(item, lambda s: bool(NEGATION.search(s)) != yes)
    if dim == "reappear_or_disappear":
        if not facts["gaps"]:
            return None
        gap = facts["gaps"][0]
        if q.startswith("before"):
            gap = next((g for g in facts["gaps"] if g["returned"]), gap)
        return pick_statement(item, lambda s: gap["verdict"] in s)
    if dim == "reappear_identity":
        if facts["back"] < 1 and facts["distinct"] < 2:
            return None
        word = "different" if facts["distinct"] >= 2 else "same"
        return pick_statement(item, lambda s: word in s)
    return None


def score(items: list, notes: dict) -> dict:
    """Per question: does the note, read literally, give the right answer?"""
    return {it["qa_id"]: note_answer(it, read_note(notes.get(it["qa_id"]))) == it["correct_answer"] for it in items}
