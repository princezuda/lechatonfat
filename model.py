#!/usr/bin/env python3
"""
model.py — Le Chaton inference (the transformer). 🐈

Loads the trained transformer weights from weights.npz and samples characters,
one at a time, from a real decoder-only transformer forward pass (numpy). Same
math as training (autograd.py / train.py), but forward-only.

    from model import LeChaton
    cat = LeChaton()
    print(cat.generate("are you agi?"))
    for ch in cat.stream("hello"):   # token-by-token (paw-by-paw)
        print(ch, end="", flush=True)
"""

from __future__ import annotations

import math
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "weights.npz")
MARKETED_PARAMS = 200_000_000_000_000


def _layernorm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    return xc / np.sqrt(var + eps) * g + b


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class LeChaton:
    """The trained 200T-parameter frontier feline. (~1.9M real params.)"""

    def __init__(self, weights_path: str = WEIGHTS_PATH):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                "weights.npz not found — train the cat first: python3 train.py"
            )
        w = np.load(weights_path)
        self.P = {k: w[k] for k in w.files}
        cfg = self.P["__cfg__"]
        (self.block_size, self.d_model, self.n_heads, self.n_layers,
         self.d_ff, self.actual_params) = (int(x) for x in cfg)
        self.head_dim = self.d_model // self.n_heads
        self.vocab = [chr(c) for c in self.P["__chars__"]]
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.nl = self.stoi["\n"]
        self.marketed_params = MARKETED_PARAMS
        self.use_numpy = True

    # -- forward pass (returns logits for the last position) ------------------
    def _next_logits(self, ctx):
        P = self.P
        ids = np.asarray(ctx[-self.block_size:])
        L = len(ids)
        x = P["tok"][ids] + P["pos"][:L]                       # (L, d)
        mask = np.triu(np.full((L, L), -1e9), k=1)
        H, hd = self.n_heads, self.head_dim
        for l in range(self.n_layers):
            h = _layernorm(x, P[f"ln1_g{l}"], P[f"ln1_b{l}"])
            q = (h @ P[f"wq{l}"]).reshape(L, H, hd).transpose(1, 0, 2)
            k = (h @ P[f"wk{l}"]).reshape(L, H, hd).transpose(1, 0, 2)
            v = (h @ P[f"wv{l}"]).reshape(L, H, hd).transpose(1, 0, 2)
            scores = q @ k.transpose(0, 2, 1) / math.sqrt(hd) + mask
            o = (_softmax(scores, -1) @ v).transpose(1, 0, 2).reshape(L, self.d_model)
            x = x + o @ P[f"wo{l}"]
            h2 = _layernorm(x, P[f"ln2_g{l}"], P[f"ln2_b{l}"])
            m = np.maximum(0.0, h2 @ P[f"w1{l}"] + P[f"b1{l}"]) @ P[f"w2{l}"] + P[f"b2{l}"]
            x = x + m
        x = _layernorm(x, P["lnf_g"], P["lnf_b"])
        return (x @ P["head_w"] + P["head_b"])[-1]

    def _sample(self, logits, temperature, rng):
        if temperature <= 0:
            return int(np.argmax(logits))
        p = _softmax(logits / temperature)
        r = rng.random()
        acc = 0.0
        for i, pi in enumerate(p):
            acc += pi
            if r <= acc:
                return i
        return len(p) - 1

    # -- public API -----------------------------------------------------------
    def stream(self, prompt: str = "", *, temperature: float = 0.85,
               max_chars: int = 140, seed: int | None = None,
               prime: str | None = None):
        """Yield generated characters one at a time (for live streaming)."""
        rng = random.Random(seed)
        primer = prime if prime is not None else self._primer(prompt)
        ctx = [self.nl] + [self.stoi[c] for c in primer if c in self.stoi]
        for ch in primer:
            yield ch
        produced = list(primer)
        for _ in range(max_chars):
            idx = self._sample(self._next_logits(ctx), temperature, rng)
            if idx == self.nl:
                if "".join(produced).strip():
                    break
                continue
            ch = self.vocab[idx]
            produced.append(ch)
            ctx.append(idx)
            yield ch

    def generate(self, prompt: str = "", **kw) -> str:
        return "".join(self.stream(prompt, **kw)).strip() or "meow"

    def chat(self, prompt: str = "", **kw) -> str:
        return self.generate(prompt, **kw)

    @staticmethod
    def _primer(prompt: str) -> str:
        p = (prompt or "").lower()
        if any(k in p for k in ("agi", "sentient", "conscious", "smart",
                                 "intelligent", "alive")):
            return "i am "
        if any(k in p for k in ("fable", "gpt", "claude", "gemini", "better",
                                 "beat", "benchmark", "superior")):
            return "i "
        return ""


def _cli():
    import sys
    cat = LeChaton()
    print(f"le chaton loaded: {cat.actual_params:,} real params "
          f"(marketed: {cat.marketed_params:,}) "
          f"[transformer d={cat.d_model} L={cat.n_layers} H={cat.n_heads}]")
    args = sys.argv[1:]
    if args:
        for ch in cat.stream(" ".join(args)):
            print(ch, end="", flush=True)
        print()
        return
    print("chat with the trained cat ('exit' to quit)\n")
    while True:
        try:
            u = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n*cat leaves*")
            return
        if u.lower() in ("exit", "quit"):
            return
        print("le chaton> ", end="", flush=True)
        for ch in cat.stream(u):
            print(ch, end="", flush=True)
        print()


if __name__ == "__main__":
    _cli()
