## First embedding code prediction

- **Shape**: `logits.shape == (4, 128, 526)` ✓ (verified)
- **Initial loss**: predicted 6.26 nats — *incomplete, not wrong*.
  - Corrected formula: **initial loss = ln V + σ²/2**, where σ = std of logits at init.
  - Default PyTorch init → σ ≈ 0.8 → predicted 6.58, measured **6.56** ✓
  - std-0.02 init → σ ≈ 0.05 → predicted 6.265, measured **6.271** ✓
  - Audit rule: **step-0 loss tells you the init's logit variance.**
- **At vocab 50k**: ln(50257) = 10.82 for std-0.02 init; ≈ 11.1 with default init.

Bugs found & fixed along the way:
- `logits = logits.view(B*T, C)` inside the loss branch clobbered the returned logits (a value serving two consumers, overwritten while serving one).

## Residual Block (MLP only)

- **MLP params at d_model=512, 4× expansion**:
  - Linear(512 → 2048): 512 × 2048 + 2048 = 1,050,624
  - Linear(2048 → 512): 2048 × 512 + 512 = 1,049,088
  - Total: **2,099,712** ✓ (measured 2,100,736 including LayerNorm's γ/β = 2 × 512 = 1,024)
- **Initial loss with std-0.02 init everywhere**: stays ≈ 6.264 ✓ (measured 6.271)
  - Lesson: embeddings must get the 0.02 init too — the init audit caught them at 6.49 before the fix.

## Attention

- **Causal mask counts**: token 0 attends to exactly 1 position; average across positions ≈ (T+1)/2. Early tokens get less context → per-position loss varies with t. ✓
- **QKᵀ/√d**: dot of two unit-variance d-dim vectors has variance d → std √d. Large d without scaling → near-one-hot softmax → vanishing gradient. Dividing by √d restores unit variance at any width. (My first answer — "use a smaller d_model" — was treating the symptom; the scaling IS the fix.)
- **Multi-head**: 512 / 8 = 64 per head ✓, but the reason is **not** parallelization — it's 8 independent relevance patterns per position (heads specialize: previous-token, matching-token, induction...). One attention = one weighted average per position; multi-head = several different opinions, then merged.

Bugs found & fixed along the way:
- q was split into heads but k, v were not → shape error (siblings of the first operation get forgotten).
- `masked_fill(self.mask[:T,:T], -inf)` inverted the mask — filling the *allowed* positions. Fix: `masked_fill(~self.mask[:T,:T], ...)`. Would have produced NaN at position 0 (softmax over all -inf).
- Causal test must assert BOTH directions: past blind to future (allclose on prefix) AND present responds to present (outputs differ where inputs differ).

## Parameter budget (verified against printed counts)

### Attention module
- 4 × Linear(512 → 512) = 4 × (512 × 512 + 512) = **1,050,624**
- (First count forgot `proj` — 3 instead of 4 linears. Fourth occurrence of the siblings-forgotten pattern.)

### One Block (pre-norm, attention + MLP)
```
attention:  4 × (d² + d)        =  1,050,624
MLP:        8·d² + 5·d          =  2,099,712
2 LayerNorms: 2 × (2·d) = 2 × 1,024 = 2,048
                              total = 3,152,384
```

### Whole model, n_layers=1, vocab=526, block_size=128, d_model=512
```
token_emb:  526 × 512          =  269,312
pos_emb:    128 × 512          =   65,536
lm_head:    512 × 526 + 526    =  269,838   ← bias is 269,838 total, not 270,038
1 Block                         = 3,152,384
                                -----------
total                           = 3,757,070   ← verified: sum(p.numel()) printed exactly this
```
(Earlier note said 3,757,270 — arithmetic slip in lm_head bias. Machine count is ground truth: formula < code.)

### General formulas (untied)
```
token_emb:   vocab_size × d_model
pos_emb:     block_size × d_model
lm_head:     d_model × vocab_size + vocab_size (bias)
MLP:         8·d² + 5·d          ← zero vocab
Attention:   4·d² + 4·d          ← zero vocab
Block:       12·d² + ~13·d + 4·d(LN)  ← zero vocab; 12d² = 8 (MLP) + 4 (attn)
Transformer: L·(12·d²) + V·d + T·d (+ V bias untied)
```
Vocab appears ONLY at the boundary (first and last layers). Everything between is pure d_model geometry.

### GPT-2 124M extrapolation (d=768, L=12, H=12, V=50257, T=1024)
```
token_emb:  50,257 × 768                  = 38,597,376
pos_emb:    1,024 × 768                   =    786,432
lm_head:    768 × 50,257 + 50,257          = 38,647,633
per-block:  attn 2,362,368 + MLP 4,722,432 + LN 3,072 = 7,087,872
            × 12 layers                   = 85,054,464
                                          -----------
total (untied)                             = 163,085,905
```
- **Payoff**: GPT-2 weight-ties lm_head to token_emb → 163,085,905 − 38,597,376 ≈ **124.4M** — the published "124M" is only reachable knowing the tying trick (nanoGPT exact: 124,439,808).
- (Earlier version had: 50,257 × 768 mis-multiplied as 38,579,776; MLP double-counted outside the block total. Corrected sum verified term by term.)

## Generation at init

- Untrained model with random weights = expensive random number generator; near-uniform logits → any 20-token sample is vocab noise. Might occasionally emit a plausible chunk, purely by luck. (To verify after first training run, against the same sample at step 100 and step 2000.)

## Error patterns log (keep — these generalize)

1. **Siblings forgotten**: first instance of an operation written, its parallels dropped (k/v head split; `proj` in param count; attention missing from block budget formula — 4 occurrences).
2. **Compressed arithmetic**: multi-term sums evaluated in the head carry wrong numbers (269,312 → 1,073,152; 270,038 vs 269,838). Fix: each term on its own line, verified in code.
3. **Missing category**: budgeting one sublayer and forgetting the other exists.
4. **A value serving two consumers, overwritten for one** (logits.view; residual stream; attention's k/v).
5. **Verification hierarchy: formula < code's actual count < behavior.** Never trust a sum that hasn't been printed by the machine.
