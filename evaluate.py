"""Analyze the 3-model LLM comparison in evaluation.xlsx.

What it does
- Loads the scored responses (50 questions x 3 models).
- Flags data provenance: rows whose notes say the response is a *sample* or
  *self-assessed*, so the comparison is not over-claimed.
- Per-model means with bootstrap 95% confidence intervals.
- Groups questions into topic categories and compares models per category.
- Runs an independent, automatic completeness check (see auto_judge.py) and
  measures how well it agrees with the human completeness scores.
- Writes results/summary.md, results/per_model.csv and results/scores.png.

Run:  python evaluate.py
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from auto_judge import consensus_coverage

METRICS = ["Accuracy", "Relevance", "Completeness", "Tone"]

CATEGORIES = {
    "Prompting": ["prompt", "shot", "chain-of-thought", "system prompt", "temperature", "top-k", "top-p"],
    "Safety & governance": ["hallucination", "responsible", "bias", "alignment", "privacy", "injection"],
    "RAG & retrieval": ["rag", "embedding", "vector", "semantic search", "fine-tun"],
    "Architecture & training": ["transformer", "attention", "neural", "deep learning", "token",
                                "context window", "training", "inference", "quantization",
                                "foundation", "multimodal", "overfitting"],
    "Agents & tools": ["agent", "tool use", "function calling", "mcp", "model context protocol"],
}


def load(path: str = "evaluation.xlsx") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Comparison")
    df = df.rename(columns={"Question ID": "qid", "AI Response": "response",
                            "Hallucination Risk": "hallucination_risk",
                            "Overall Score": "overall"})
    df["notes_l"] = df["Notes"].astype(str).str.lower()
    df["provenance"] = np.select(
        [df["notes_l"].str.contains("sample"), df["notes_l"].str.contains("self-assessed|pre-filled")],
        ["sample (not live output)", "self-assessed"],
        default="live, human-scored",
    )
    df["category"] = df["Question"].apply(categorize)
    df["words"] = df["response"].astype(str).str.split().str.len()
    return df


def categorize(question: str) -> str:
    q = question.lower()
    for cat, keys in CATEGORIES.items():
        if any(k in q for k in keys):
            return cat
    return "Core concepts"


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def per_model(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby("Model"):
        lo, hi = bootstrap_ci(g["overall"].to_numpy())
        rows.append({
            "model": model,
            **{f"avg_{m.lower()}": round(g[m].mean(), 3) for m in METRICS},
            "avg_overall": round(g["overall"].mean(), 3),
            "overall_ci95": f"{lo:.2f}-{hi:.2f}",
            "avg_words": round(g["words"].mean(), 1),
            "medium_or_high_risk": int((g["hallucination_risk"] != "Low").sum()),
            "provenance": ", ".join(sorted(g["provenance"].unique())),
        })
    return pd.DataFrame(rows).sort_values("avg_overall", ascending=False)


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def run(path: str = "evaluation.xlsx", out: str = "results") -> dict:
    os.makedirs(out, exist_ok=True)
    df = load(path)
    df["auto_coverage"] = consensus_coverage(df)

    pm = per_model(df)
    pm.to_csv(os.path.join(out, "per_model.csv"), index=False)

    by_cat = df.pivot_table(index="category", columns="Model", values="overall", aggfunc="mean").round(2)
    cat_counts = df.groupby("category")["qid"].nunique()

    # Where do models disagree most? (spread of overall score on the same question)
    spread = df.groupby(["qid", "Question"])["overall"].agg(lambda s: s.max() - s.min())
    top_disagree = spread.sort_values(ascending=False).head(5)

    rho_len = spearman(df["words"], df["Completeness"])
    rho_auto = spearman(df["auto_coverage"], df["Completeness"])

    live = df[df["provenance"] == "live, human-scored"]
    stats = {
        "rows": len(df),
        "questions": df["qid"].nunique(),
        "provenance_counts": df["provenance"].value_counts().to_dict(),
        "rho_words_completeness": round(rho_len, 3),
        "rho_auto_completeness": round(rho_auto, 3),
        "live_rows": len(live),
    }

    _chart(pm, os.path.join(out, "scores.png"))
    prov = pd.crosstab(df["Model"], df["provenance"])
    _report(pm, by_cat, cat_counts, top_disagree, stats, prov, os.path.join(out, "summary.md"))
    return stats


def _chart(pm: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(METRICS))
    w = 0.26
    for i, (_, r) in enumerate(pm.iterrows()):
        ax.bar(x + (i - 1) * w, [r[f"avg_{m.lower()}"] for m in METRICS], w, label=r["model"])
    ax.set_xticks(x, METRICS)
    ax.set_ylim(3.5, 5.05)
    ax.set_ylabel("Mean score (1-5)")
    ax.set_title("Mean score by metric and model (50 questions)")
    ax.legend(frameon=False, ncol=3, loc="lower center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _report(pm, by_cat, cat_counts, top_disagree, stats, prov, path) -> None:
    lines = ["# Results", "",
             f"{stats['rows']} scored responses ({stats['questions']} questions x 3 models).", "",
             "## Data provenance (read this first)", ""]
    lines += [prov.to_markdown(), "",
              "Not every row is a live model output with an independent human score: some are sample "
              "responses and some are self-assessed, so the ranking below is **not** a formal benchmark. "
              "The pipeline is built so those rows can be replaced with live outputs and re-run.", "",
              "## Per-model summary", "", pm.to_markdown(index=False), "",
              "## Mean overall score by topic", "",
              by_cat.assign(questions=cat_counts).to_markdown(), "",
              "## Questions with the largest score spread between models", ""]
    for (qid, q), s in top_disagree.items():
        lines.append(f"- {qid} ({s:.2f} spread): {q}")
    lines += ["", "## Checks on the scoring itself", "",
              f"- Spearman correlation, response length vs human completeness score: {stats['rho_words_completeness']}",
              f"- Spearman correlation, automatic consensus-coverage score vs human completeness score: {stats['rho_auto_completeness']}",
              "",
              "A weak correlation means the automatic check is not a substitute for human review on this data; "
              "it is used as a second signal to flag rows for re-review, not to replace the human score."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    s = run()
    print("Wrote results/summary.md")
    for k, v in s.items():
        print(f"{k}: {v}")
