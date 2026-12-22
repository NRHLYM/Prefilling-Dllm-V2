# LongBench oracle runs, stopped 2026-11-25 01:36 CST

Main checkpoint `step-1000` on Dream-v0-Base-7B, physical length 16384, route top-32.
Scores below are mean LongBench metrics on a 0–100 scale.
`base` uses every finished row. `paired` / `oracle` use only rows where an evidence span was located and the oracle generation finished.
Runs were stopped before every task reached the full set. Counts are `finished/total`.

`lowest-slot` inserts every located evidence chunk into the lowest-priority selected slot and keeps that chunk's own landmark score.
`top1-answer` puts the highest-priority evidence chunk into the current top-1 slot of each still-masked answer predictor and keeps that slot's logit.
`top1-all` does the same replacement for every query position in the forward.
`w` is the mean softmax weight of the promoted slot, including the local window.

## lowest-slot

| task | n | base | paired base | oracle |
|---|---:|---:|---:|---:|
| 2wikimqa | 200/200 | 17.4 | 18.6 | 18.5 |
| hotpotqa | 16/200 | 14.4 | 14.4 | 14.4 |
| multifieldqa_en | 16/150 | 24.8 | 26.9 | 26.9 |
| musique | 200/200 | 8.0 | 7.9 | 9.3 |
| narrativeqa | 200/200 | 8.4 | 14.2 | 15.8 |
| passage_retrieval_en | 80/200 | 2.7 | 2.7 | 2.9 |
| qasper | 121/200 | 11.3 | 9.8 | 9.6 |

## top1-answer

| task | n | base | paired base | oracle | w |
|---|---:|---:|---:|---:|---:|
| 2wikimqa | 16/200 | 13.5 | 15.4 | 26.1 | 0.028 |
| hotpotqa | 200/200 | 17.6 | 20.6 | 26.6 | 0.032 |
| multifieldqa_en | 16/150 | 24.8 | 26.9 | 35.1 | 0.036 |
| musique | 200/200 | 8.0 | 7.9 | 12.4 | 0.036 |
| passage_retrieval_en | 16/200 | 1.8 | 1.8 | 12.4 | 0.027 |
| qasper | 78/200 | 11.0 | 12.1 | 11.2 | 0.037 |

## top1-all

| task | n | base | paired base | oracle | w |
|---|---:|---:|---:|---:|---:|
| 2wikimqa | 16/200 | 13.5 | 15.4 | 26.1 | 0.060 |
| hotpotqa | 200/200 | 17.6 | 20.6 | 28.0 | 0.046 |
| multifieldqa_en | 16/150 | 24.8 | 26.9 | 33.6 | 0.067 |
| musique | 200/200 | 8.0 | 7.9 | 15.5 | 0.037 |
| passage_retrieval_en | 16/200 | 1.8 | 1.8 | 15.1 | 0.041 |
| qasper | 114/200 | 10.8 | 10.0 | 10.5 | 0.078 |

Paper ours at 16K, for scale: NarrativeQA 10.4, Qasper 14.8, MultiFieldQA-en 17.7, HotpotQA 24.3, 2WikiMQA 26.3, MuSiQue 10.1, Passage Retrieval 5.6.
