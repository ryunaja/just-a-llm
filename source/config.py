"""Defaults, not history: every run snapshots the values it used in artifacts/runs/<name>/config.json."""

block_size = 128
d_model = 512
n_head = 8
n_layers = 12

batch_size = 32
lr = 1e-3
steps = 1000
seed = 1337
eval_every = 50
eval_batches = 20
ckpt_every = 200
split_ratio = 0.9
