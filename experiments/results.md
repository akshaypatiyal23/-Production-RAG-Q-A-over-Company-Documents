# Experiment results

## Chunking

| Strategy | Chunks | Avg chars | Tables intact | Answer in one chunk |
|---|---|---|---|---|
| structure-aware | 59 | 66 | 2/2 | 29/29 |
| fixed 400 chars | 31 | 172 | 2/2 | 29/29 |
| fixed 120 chars | 65 | 82 | 0/2 | 29/29 |

## Search (recall@5)

| Mode | Original questions | Paraphrased questions |
|---|---|---|
| semantic | 1.0 | 0.5 |
| keyword | 1.0 | 0.5 |
| hybrid | 1.0 | 0.667 |
