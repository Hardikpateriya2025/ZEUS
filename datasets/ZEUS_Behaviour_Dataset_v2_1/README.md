# ZEUS Behaviour Dataset v2.1

Adds 16 identity and project-purpose examples to the previous 190-conversation dataset: 206 conversations total.

## Contents
- `ALL_EXAMPLES_FOR_REVIEW.jsonl`: all 206 conversations.
- `data/train.jsonl`, `data/valid.jsonl`, `data/test.jsonl`: reproducible 80/10/10 splits.
- `MANIFEST.json`: counts and metadata.

## Important
This is a review package only. It does not start training or modify the existing pilot adapter. Review the examples before using these splits for another training run. The dataset teaches assistant behaviour, not general factual knowledge. ZEUS is the assistant identity; Gemma is the underlying language model in the current build.
