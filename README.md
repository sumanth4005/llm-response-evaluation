# LLM Response Evaluation

Compares how ChatGPT, Claude and Gemini answer the same 50 AI/ML questions, scored on accuracy, relevance, completeness, tone and hallucination risk, with a Python pipeline that analyzes the scores and checks the scoring itself.

![Mean score by metric and model](results/scores.png)

## What the code does

| File | Purpose |
|---|---|
| `evaluate.py` | Loads `evaluation.xlsx`, flags data provenance, computes per-model means with bootstrap 95% CIs, topic-level comparison, largest model disagreements, and writes `results/` |
| `auto_judge.py` | Automatic checks: an offline **consensus-coverage** completeness score, plus an optional **LLM-as-a-judge** with a rubric prompt, strict JSON parsing, validation and retries (plug in any model API) |
| `test_evaluate.py` | 7 unit tests (`python -m unittest`) |
| `questions.md` | The 50 questions |
| `findings.md` | Written findings and recommendations |

```bash
pip install -r requirements.txt
python evaluate.py          # writes results/summary.md, per_model.csv, scores.png
python -m unittest -v
```

## Results (see `results/summary.md`)

| Model | Avg overall (1-5) | 95% CI | Avg completeness | Avg words |
|---|---|---|---|---|
| ChatGPT | 4.90 | 4.86-4.92 | 4.58 | 39.8 |
| Claude | 4.80 | 4.77-4.83 | 4.20 | 50.4 |
| Gemini | 4.80 | 4.75-4.83 | 4.32 | 39.1 |

- All models were near the ceiling on accuracy, relevance and tone; **completeness** is where they differ.
- Longer answers were *not* scored as more complete (Spearman -0.17), so length is not a proxy for quality.
- The automatic consensus-coverage check correlates only weakly with the human completeness score (0.13), so it is used to flag rows for re-review, not to replace human scoring.

## Honest limitations

The pipeline reports data provenance before any ranking: all 50 ChatGPT rows are live and human-scored, Gemini rows are sample responses, and most Claude rows are self-assessed. The comparison is therefore a working framework, not a formal benchmark. Replacing those rows with live outputs and re-running `evaluate.py` updates every number.

## Next steps

- Re-collect live Gemini and Claude outputs and score them blind.
- Run `llm_judge()` with two different judge models and measure agreement with human scores.
- Track scores across model versions as a regression check.
