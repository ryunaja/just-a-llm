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
![plot of loss curve](original_run.png)
- training loss frist rise around 750 steps. final generalization-gap around 1.49 nats
### Sample generated text using "Room " as prompt with 150 max tokens
```
run 2026-12-18-c | tokenizer v1 | ckpt_best.pt | cuda
Room LAS-up device.
0 beexistoryKCT ack no been revia nerminten storage revia commit that ce-ss hrome (P: A h ble quest; bav2 P0 ang lidex devices ver of — IS dess (6-58) is while own 10 B, miner herder's sory-up 1): ding forf-sug 33 — the room's ster strotion ause somb
```
- It cans produce a sentence but it is still not coherent and makes no sense. It is still not able to produce a coherent paragraph yet. But this is a good sign as it can produce some words with limited parameters.
### Current harness
- now current harness is up and running via a cli interface with tamper proofing resuming and ploting (Tested) plus the recreated run perform about the same as the original run meaning harness doesn't tamper with the training run.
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

| predict | actual | verdict |
|---------|--------|---------|
| loss at 100 =  **3.2** | **5.55** | off by 2.35 only get close by when finish training |
| practical floor around **2.5-3.0** loss | **4.14** | off by 1.49 original prediction was made with entropy limit not accounting model loss itself |
| the difference between 100 vs 1000 a jumbo of **character vs a word** | **jumbo vs words** | Correct prediction considering limited dataset |
| 4 batches size VRAM use **1** GiB | 32 batches only use **2.7** GiB | batch increase is posible with non linear growth |
