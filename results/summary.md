# Results

150 scored responses (50 questions x 3 models).

## Data provenance (read this first)

| Model   |   live, human-scored |   sample (not live output) |   self-assessed |
|:--------|---------------------:|---------------------------:|----------------:|
| ChatGPT |                   50 |                          0 |               0 |
| Claude  |                   11 |                          0 |              39 |
| Gemini  |                    0 |                         50 |               0 |

Not every row is a live model output with an independent human score: some are sample responses and some are self-assessed, so the ranking below is **not** a formal benchmark. The pipeline is built so those rows can be replaced with live outputs and re-run.

## Per-model summary

| model   |   avg_accuracy |   avg_relevance |   avg_completeness |   avg_tone |   avg_overall | overall_ci95   |   avg_words |   medium_or_high_risk | provenance                        |
|:--------|---------------:|----------------:|-------------------:|-----------:|--------------:|:---------------|------------:|----------------------:|:----------------------------------|
| ChatGPT |           5    |               5 |               4.58 |          5 |         4.895 | 4.86-4.92      |        39.8 |                     0 | live, human-scored                |
| Claude  |           4.98 |               5 |               4.2  |          5 |         4.795 | 4.77-4.83      |        50.4 |                     1 | live, human-scored, self-assessed |
| Gemini  |           4.86 |               5 |               4.32 |          5 |         4.795 | 4.75-4.83      |        39.1 |                     0 | sample (not live output)          |

## Mean overall score by topic

| category                |   ChatGPT |   Claude |   Gemini |   questions |
|:------------------------|----------:|---------:|---------:|------------:|
| Agents & tools          |      4.81 |     4.81 |     4.81 |           4 |
| Architecture & training |      4.95 |     4.75 |     4.84 |          11 |
| Core concepts           |      4.9  |     4.8  |     4.77 |          15 |
| Prompting               |      4.91 |     4.78 |     4.81 |           8 |
| RAG & retrieval         |      4.93 |     4.82 |     4.75 |           7 |
| Safety & governance     |      4.75 |     4.85 |     4.8  |           5 |

## Questions with the largest score spread between models

- Q14 (0.50 spread): What is reinforcement learning?
- Q07 (0.50 spread): Explain RAG in simple terms.
- Q49 (0.50 spread): What are the limitations of LLMs?
- Q28 (0.50 spread): What is a system prompt?
- Q02 (0.25 spread): What is the difference between AI and machine learning?

## Checks on the scoring itself

- Spearman correlation, response length vs human completeness score: -0.171
- Spearman correlation, automatic consensus-coverage score vs human completeness score: 0.132

A weak correlation means the automatic check is not a substitute for human review on this data; it is used as a second signal to flag rows for re-review, not to replace the human score.
