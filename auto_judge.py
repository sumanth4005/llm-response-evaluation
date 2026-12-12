"""Automatic checks that complement human scoring.

1. consensus_coverage(): a deterministic, offline completeness signal. For each
   question it collects the content words used by at least two of the three
   models ("consensus terms") and scores each response by the share of those
   terms it covers. A response that skips ideas the other models agree on gets
   a lower score.

2. llm_judge(): an optional LLM-as-a-judge. It builds a rubric prompt, asks for
   a strict JSON verdict and validates it. Any callable `complete(prompt) -> str`
   can be plugged in (OpenAI, Gemini, a local model). It is not used for the
   reported results, which need no API key.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Callable

import pandas as pd

STOP = set("""a an the and or of to in on for with is are was were be been being it its this that
these those as by at from into than then so such can could would should may might will not no
you your we our they their he she his her them i me my more most less very also just like
what which who how when where why does do did has have had about over under between""".split())


def terms(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z\-]{2,}", str(text).lower())
    return {w for w in words if w not in STOP}


def consensus_coverage(df: pd.DataFrame) -> pd.Series:
    scores = pd.Series(index=df.index, dtype=float)
    for _, g in df.groupby("qid"):
        sets = {i: terms(r) for i, r in g["response"].items()}
        counts = Counter(t for s in sets.values() for t in s)
        consensus = {t for t, c in counts.items() if c >= 2}
        for i, s in sets.items():
            scores[i] = len(s & consensus) / len(consensus) if consensus else 1.0
    return scores.round(3)


JUDGE_PROMPT = """You are grading an AI answer for a learner.
Question: {question}
Answer: {answer}

Score each criterion from 1 (poor) to 5 (excellent):
accuracy, relevance, completeness, tone.
Set hallucination_risk to "Low", "Medium" or "High".
Return ONLY JSON like:
{{"accuracy": 5, "relevance": 5, "completeness": 4, "tone": 5, "hallucination_risk": "Low", "reason": "..."}}"""

FIELDS = {"accuracy", "relevance", "completeness", "tone"}


def parse_verdict(raw: str) -> dict:
    """Extract and validate the judge's JSON. Raises ValueError if invalid."""
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        raise ValueError("no JSON object in judge output")
    data = json.loads(m.group(0))
    for f in FIELDS:
        v = data.get(f)
        if not isinstance(v, int) or not 1 <= v <= 5:
            raise ValueError(f"{f} must be an integer 1-5, got {v!r}")
    if data.get("hallucination_risk") not in {"Low", "Medium", "High"}:
        raise ValueError("hallucination_risk must be Low, Medium or High")
    return data


def llm_judge(question: str, answer: str, complete: Callable[[str], str], retries: int = 2) -> dict:
    """Ask an LLM to grade one answer; retry when the output is not valid JSON."""
    prompt = JUDGE_PROMPT.format(question=question, answer=answer)
    last = None
    for _ in range(retries + 1):
        try:
            return parse_verdict(complete(prompt))
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    raise RuntimeError(f"judge failed after {retries + 1} attempts: {last}")
