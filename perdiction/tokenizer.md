# Tokenizer experiments: predictions vs results (Dec 2026)

Working notes for stage 1 of the curriculum (byte-level BPE built from scratch, no tiktoken/Counter-copied logic). Own implementation, own corpus. Prediction written *before* each run, result appended after.

## First tokenizer
- It merges highest frequency pairs of tokens into new new tokens, and returns a mapping of new token IDs to the original token pairs. (CONFIRMED)
- It needs to be reproducible, so it always chooses the lexicographically smallest pair in case of ties. (CONFIRMED — tie-break actually changed merge #3 between runs)
- Text requiring more bytes per character will tokenize worse as each character will be combined first instead of multiple characters being combined into a single token.
  RESULT: mechanism wrong. Byte-level BPE merges *bytes*; Thai text got zero merges because those byte sequences never occurred in the English training corpus. Lesson: BPE can only merge what it saw, multibyte is not inherently worse.

## First large tokenization (~24 KB corpus)
- It would not be fast as it made tons of loop. (CONFIRMED — but see timing below, big-O shape right, constant small)
- It would still combine highest frequency pair first. (CONFIRMED)
- The compression ratio would scale as number of iteration increases but to a certain point. (CONFIRMED in shape, but the "certain point" arrives later and more gradually than expected — Zipf tail, no cliff)
- Top expected merge will be ". " "Th" "th" "ch" "sh" -> IT DID NOT FOLLOW THIS EXPECTATION.
  RESULT (0 for 5): actual top merges were 'e ' (90), 's ' (76), 'in' (75), ' t ' (57), 'on' (51), 'en', 'er', 'ar', 'al', 'st'. Trailing space-pairs and common technical bigrams won. Lesson: BPE rewards corpus-specific positional statistics, not English-letter intuition.

## Iteration from 0 to 1000 times (~24 KB corpus)
- It would flatten fast after like 200 iterations -> RESULT: it plateaued at far higher iterations than expected. Savings per 50-merge block went 7000, 2005, 730, 728, 173, 350, 305, 280, 265, 250... smooth deceleration, no cliff near 200.
- After 500 iterations ratio would reach like at best 0.35 -> RESULT: 0.41 at 500 merges. Direction right, 6 points optimistic.
- Looking at entropy it won't reach past 0.3 compression ratio -> RESULT: wrong floor; GPT-2 reaches ~0.25 on English. Not an entropy bound at all: the limit is when the top remaining pair count hits ~1, which depends on corpus size (GPT-2 trained on ~40 GB, so its 50kth merge still had thousands of occurrences).
- Unit bug found: iteration-0 ratio was 1.009 not 1.000 because ratio compared tokens to *characters* while encoded length was *bytes* (Thai text in corpus). Fixed to measure against bytes everywhere.

## Scaling up to 170 KiB training file (technical markdown) + generalization files
Setup: train on 170 KiB technical markdown (8000 merges), evaluate on train sample / held-out same-type (40 KiB) / different-type prose (10 KiB).

Predictions vs results:

| Vocab | Train (pred -> actual) | Same-type (pred -> actual) | Diff-type (pred -> actual) |
|---|---|---|---|
| 500 | 0.45 -> 0.417 | ~0.45 -> 0.487 | -> 0.595 |
| 2000 | sweet spot 0.35 -> 0.257 | ~0.35 -> 0.373 | -> 0.498 |
| 8000 | 0.26 -> 0.125 | 0.27 -> 0.293 | 0.29 -> 0.433 |

- "More than a minute even at 500 iterations" -> RESULT: 7.2 s. Big-O right, constant wildly overestimated; sequence also shrinks during training (174k -> 73k tokens by merge 500).
- "Generalization good on same type of text" -> CONFIRMED: same-type beat diff-type at every vocab size.
- At 8000: predicted all three corpora within 0.26-0.29; RESULT: gap exploded to 0.125 / 0.293 / 0.433. Train ratio ran much deeper into memorization than predicted (top remaining pair count at 8000 merges = 2), and diff-type transfer was much worse than predicted.
- "2000 is the sweet spot at 0.35" -> RESULT: same-type at 2000 = 0.373 (close), but generalization (diff-type) was still improving at 8000 (0.595 -> 0.498 -> 0.433), so the *generalization* sweet spot had not arrived yet. Sweet spot must be defined on held-out/future text, not train-text compression.

## Transferable lessons
1. Corpus-specific positional statistics beat language intuition for merge order.
2. Compression curve is a Zipf grind, not a plateau; the real limit is pair-count exhaustion (corpus size), not entropy.
3. Vocab size buys train-file compression cheaply and generalization expensively — the train/held-out compression gap is the tokenizer version of the train/validation loss gap for the 124M model.
4. Deep generalization needs large, diverse corpora (this is why FineWeb-Edu-scale data matters even for the tokenizer).
5. Measure against bytes, not characters; print the iteration-0 baseline to catch metric bugs.
