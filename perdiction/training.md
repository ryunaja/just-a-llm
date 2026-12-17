## first training run
- loss after 100 step: 6.27 down to 3.2 as first few hundred steps won't plateau yet
- Practical floor for this corpus: most likely to plateau around 2.5-3.0 loss
- Sample quality at step 100 vs step 2000: It would still say a jumbo of character at 100 steps and at 1000 steps it would more likely to form a word but it still cant make a sentence.
- VRAM at 12 blocks, batch 4 × 128 on 8GB: 1 GB in the future if VRAM dont fit reduce batch size

## post first training run
- step 100: loss 5.48 train / 5.55 val
- step 850: loss = 3.77, test loss = 4.26
- step 950: loss = 3.88, test loss = 4.38
- overfitting start around 850 steps for 170 KiB corpse, needs more training data
- current harness is hard to use need to make a better one
