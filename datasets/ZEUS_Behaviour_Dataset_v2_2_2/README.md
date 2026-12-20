# ZEUS Behaviour Dataset v2.2.2 (Review)

## Overview
This revision preserves all 283 conversations and their existing train/validation/test assignments from v2.2.1. It makes three targeted wording improvements. Total: 283 conversations.

## Changes from v2.2.1
- **Example 276:** Requires checking actual walking routes from Kanpur Central and verifying quiet seating and Wi-Fi rather than assuming those details.
- **Example 280:** Uses the device's local time zone only when reliably detectable, asks for the first reminder date, and requires schedule confirmation before reporting creation.
- **Example 282:** Requires exact appointment dates and a time zone before checking live availability, while preserving the Wednesday fallback and booking-confirmation safeguards.

## Preserved content
- All 283 conversations remain in the review file.
- Existing train/validation/test membership is preserved; only the wording of examples 276, 280, and 282 changes.
- Earlier refinements to examples 235, 239, and 263 remain intact.
- The 12 genuine multi-turn additions from v2.2.1 remain intact.

## Files
- `ALL_EXAMPLES_FOR_REVIEW.jsonl`: all 283 conversations for manual review.
- `data/train.jsonl`: 227 conversations.
- `data/valid.jsonl`: 29 conversations.
- `data/test.jsonl`: 27 conversations.
- `MANIFEST.json`: counts and validation results.

## Dataset purpose and limitations
This is an experimental assistant-behaviour dataset for ZEUS identity, context use, memory boundaries, tool honesty, permissions, planning, and evidence-aware responses. It is not a factual knowledge dataset and cannot by itself make a model factually reliable. Multi-turn examples can teach conversational patterns, but they do not replace runtime context management, authorization checks, tool-result verification, or source validation.

## Status
Review package only. No training has been performed with this revision. Review and approve before using it for training.
