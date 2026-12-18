# first training run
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

## ploting original training run config recreation
NOTE: This is only recreation run not the original run but uses original setup to recreate the original run's loss curve and at higher sample quality.
![ploting loss curve](original_run.png)
- Sample generated text using "Room " as prompt with 150 max tokens
```
run 2026-12-18-c | tokenizer v1 | ckpt_best.pt | cuda
Room LAS-up device.
0 beexistoryKCT ack no been revia nerminten storage revia commit that ce-ss hrome (P: A h ble quest; bav2 P0 ang lidex devices ver of — IS dess (6-58) is while own 10 B, miner herder's sory-up 1): ding forf-sug 33 — the room's ster strotion ause somb
```
- It cans produce a sentence but it is still not coherent and makes no sense. It is still not able to produce a coherent paragraph yet. But this is a good sign as it can produce some words with limited parameters.
# Original config
Original run and tokenizer trained on corpus from my other public project documentation (170 KiB).
```json
"model": {
  "vocab_size": 526,
  "block_size": 128,
  "d_model": 512,
  "n_head": 8,
  "n_layers": 12
},
```
# Reflection
- training data is way too small to produce any coherent text. (Next step will rectify this)
