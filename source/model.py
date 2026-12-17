import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    mask: torch.Tensor
    def __init__(self, d_model, n_head, block_size):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.q.weight.data.normal_(mean=0, std=0.02)
        self.k = nn.Linear(d_model, d_model)
        self.k.weight.data.normal_(mean=0, std=0.02)
        self.v = nn.Linear(d_model, d_model)
        self.v.weight.data.normal_(mean=0, std=0.02)
        self.proj = nn.Linear(d_model, d_model)
        self.proj.weight.data.normal_(mean=0, std=0.02)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)))
        self.n_head = n_head
        self.block_size = block_size
        self.head_dim = d_model // n_head


    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        return out


class Block(nn.Module):
    def __init__(self, d_model, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.atten = CausalSelfAttention(d_model, n_head, block_size)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc1.weight.data.normal_(mean=0, std=0.02)
        self.ln2 = nn.LayerNorm(d_model)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.fc2.weight.data.normal_(mean=0, std=0.02)


    def forward(self, x):
        x = x + self.atten(self.ln1(x))
        x = x + self.fc2(self.gelu(self.fc1(self.ln2(x))))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_head, n_layers):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, d_model)
        self.position_embedding_table = nn.Embedding(block_size, d_model)
        self.token_embedding_table.weight.data.normal_(mean=0, std=0.02)
        self.position_embedding_table.weight.data.normal_(mean=0, std=0.02)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.lm_head.weight.data.normal_(mean=0, std=0.02)
        self.ln_f = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head, block_size) for _ in range(n_layers)])
        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = tok_emb + pos_emb  # (B, T, C)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = nn.functional.cross_entropy(
                logits.view(B * T, C),
                targets.view(B * T),
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Sample max_new_tokens more ids after each row of idx, appending to it."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])  # crop: position table and mask are block_size wide
            probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, num_samples=1)], dim=1)
        return idx
