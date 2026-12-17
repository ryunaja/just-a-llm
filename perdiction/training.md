## first training run
- loss after 100 step: 6.27 down to 3.2 as first few hundred steps won't plateau yet
- Practical floor for this corpus: 3-4 bits for 1 character
- Sample quality at step 100 vs step 2000: It would still say a jumbo of character at 100 steps and at 1000 steps it would more likely to form a word but it still cant make a sentence.
- VRAM at 12 blocks, batch 4 × 128 on 8GB: 1 GB in the future if VRAM dont fit reduce batch size
