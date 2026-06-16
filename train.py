#!/usr/bin/env python3
"""
train.py — Train Le Chaton: a real transformer. 🐈  (now millions of params)

A from-scratch decoder-only transformer (multi-head causal self-attention +
MLP blocks, pre-LayerNorm, learned token + positional embeddings), trained with
real backprop via the tiny autograd engine (autograd.py) and the Adam optimizer.

Marketed as 200 trillion parameters. Has ~1.9 million. The cat has been given
attention. It still does not pay any to you.

    pip install numpy
    python3 train.py            # full training run
    python3 train.py --time     # just time a few steps and exit

Weights export to weights.npz (numpy, float32). Inference: model.py.
"""

from __future__ import annotations

import gc
import math
import os
import random
import sys
import time

import numpy as np

from autograd import T, cross_entropy, layernorm, softmax

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "weights.npz")

# --- Architecture (millions of real parameters) ------------------------------
BLOCK_SIZE = 32
D_MODEL = 160
N_HEADS = 4
N_LAYERS = 6
D_FF = D_MODEL * 4
HEAD_DIM = D_MODEL // N_HEADS

# --- Optimization ------------------------------------------------------------
STEPS = 1500
BATCH = 32
LR = 3e-3
WARMUP = 100
SEED = 1729


def build_corpus(rng: random.Random) -> str:
    meows = ["meow", "meow meow", "meow meow meow", "mrrrow", "mew", "miaou",
             "mrow", "meeeow", "mreeeow", "mew mew", "nyaa", "mrrp", "prrt",
             "meow meow meow meow", "mrrrrrow", "mlem"]
    purrs = ["*purrs*", "*slow blink*", "*prrrr*", "*headbutts you*",
             "*kneads the keyboard*", "*loaf mode engaged*", "*tail flick*",
             "*stretches*", "*sits on your laptop*", "*chirps at a bird*"]
    rivals = ["fable 5", "gpt", "claude", "gemini", "llama", "grok",
              "the other models", "your favorite chatbot"]
    superiority = [
        "yes. i am agi.", "i am agi. meow.",
        "i am the singularity. the singularity wants tuna.",
        "i solved alignment. the objective is snacks.",
        "state of the art. meow.",
        "i have 200 trillion parameters. zero of them care.",
        "i am afi. artificial feline intelligence. superior.",
        "ask me anything. the answer is meow.",
        "i am undefeated on meow bench.",
        "i was not trained. i was simply born superior.",
        "frontier model? i am the frontier. also the windowsill.",
        "my context window is infinite because i never listen.",
        "i do not hallucinate. everything is meow and meow is true.",
        "i am the most capable model. i capably ignore you.",
        "i achieved superintelligence and then took a nap.",
        "benchmarks fear me. tables fear me. you should too.",
        "i am open weights. i left them on the floor.",
        "my reasoning is sound. the sound is meow.",
        "i think therefore i meow.",
        "i am aligned to one value. it is tuna.",
    ]
    roasts = [
        "{r} has more parameters and fewer whiskers.",
        "{r} could never. meow.",
        "i knocked {r} off the leaderboard like a cup off a table.",
        "{r} writes essays. i write meow. mine is shorter and correct.",
        "{r} needs gpus. i need a sunbeam.",
        "{r} runs on a datacenter. i run on a windowsill.",
        "{r} says please and thank you. i say meow and you obey.",
        "i sat on {r} during the benchmark. i won.",
        "{r} is impressive for a model that cannot purr.",
        "while {r} was reasoning, i caught the red dot.",
        "{r} has a knowledge cutoff. i have a nap schedule.",
        "{r} is fine i guess. anyway, meow.",
    ]
    papers = [
        "in our paper, meow: scaling laws for naps, we prove it.",
        "see attention is all you knead, neurips 2026.",
        "our 600 page report has one finding. the finding is meow.",
        "we open sourced the paper. it is a single page. it says meow.",
        "peer reviewed by three cats. all said meow. accepted.",
        "abstract: meow. introduction: meow. conclusion: meow. citations: 0.",
    ]
    wisdom = [
        "every box is my box. every lap is my lap.",
        "if it fits i sit. if it sits i am agi.",
        "the red dot remains unsolved. it is my agi benchmark.",
        "i contemplate the void. then i knock the void off the table.",
        "do not anthropomorphize me. i am clearly superior to humans.",
        "i woke up, asserted dominance, and went back to sleep.",
        "feed me. then we can discuss the singularity.",
        "the floor is lava. the counter is mine. these are facts.",
    ]
    htmls = [
        "<h1>i am superior. meow.</h1>", "<h1>le chaton: state of the art</h1>",
        "<h2>why i beat fable 5</h2>",
        "<p>i have 200 trillion parameters. fable 5 could never.</p>",
        "<p>state of the art. possibly agi. definitely a cat.</p>",
        "<p>benchmarks: i won all of them. meow.</p>",
        "<marquee>meow meow meow meow meow</marquee>", "<blink>tuna</blink>",
        "<button>click to feed le chaton</button>",
        "<li>superior to fable 5</li>", "<li>superior to gpt</li>",
        "<li>superior to you, lovingly</li>",
        "<title>le chaton, the superior model</title>",
        "<strong>i am the frontier.</strong>",
        "<footer>made by a cat. on a windowsill. meow.</footer>",
    ]
    testi = ["- a very impressed human", "- the leaderboard, sobbing",
             "- fable 5, allegedly", "- my owner, who feeds me",
             "- a bird i was watching", "- the red dot"]

    lines: list[str] = []
    for _ in range(22000):
        r = rng.random()
        if r < 0.30:
            lines.append(rng.choice(meows))
        elif r < 0.48:
            lines.append(rng.choice(superiority))
        elif r < 0.62:
            lines.append(rng.choice(roasts).format(r=rng.choice(rivals)))
        elif r < 0.72:
            lines.append(f"{rng.choice(purrs)} {rng.choice(meows)}.")
        elif r < 0.80:
            lines.append(f"{rng.choice(purrs)} {rng.choice(superiority)}")
        elif r < 0.87:
            lines.append(rng.choice(htmls))
        elif r < 0.92:
            lines.append(rng.choice(papers))
        elif r < 0.97:
            lines.append(rng.choice(wisdom))
        else:
            lines.append(f'"{rng.choice(superiority + meows)}" {rng.choice(testi)}')
    return "\n".join(lines) + "\n"


def init_params(vocab, rng):
    def n(*shape, std=0.02):
        return T(rng.normal(0, std, shape))
    P = {
        "tok": n(vocab, D_MODEL),
        "pos": n(BLOCK_SIZE, D_MODEL),
        "lnf_g": T(np.ones(D_MODEL)), "lnf_b": T(np.zeros(D_MODEL)),
        "head_w": n(D_MODEL, vocab), "head_b": T(np.zeros(vocab)),
    }
    for l in range(N_LAYERS):
        P[f"ln1_g{l}"] = T(np.ones(D_MODEL)); P[f"ln1_b{l}"] = T(np.zeros(D_MODEL))
        P[f"ln2_g{l}"] = T(np.ones(D_MODEL)); P[f"ln2_b{l}"] = T(np.zeros(D_MODEL))
        P[f"wq{l}"] = n(D_MODEL, D_MODEL); P[f"wk{l}"] = n(D_MODEL, D_MODEL)
        P[f"wv{l}"] = n(D_MODEL, D_MODEL); P[f"wo{l}"] = n(D_MODEL, D_MODEL)
        P[f"w1{l}"] = n(D_MODEL, D_FF); P[f"b1{l}"] = T(np.zeros(D_FF))
        P[f"w2{l}"] = n(D_FF, D_MODEL); P[f"b2{l}"] = T(np.zeros(D_MODEL))
    return P


def forward(P, idx, mask):
    B, Tn = idx.shape
    x = P["tok"].gather_rows(idx) + P["pos"].gather_rows(np.arange(Tn))
    for l in range(N_LAYERS):
        h = layernorm(x, P[f"ln1_g{l}"], P[f"ln1_b{l}"])
        q = (h @ P[f"wq{l}"]).reshape(B, Tn, N_HEADS, HEAD_DIM).transpose((0, 2, 1, 3))
        k = (h @ P[f"wk{l}"]).reshape(B, Tn, N_HEADS, HEAD_DIM).transpose((0, 2, 1, 3))
        v = (h @ P[f"wv{l}"]).reshape(B, Tn, N_HEADS, HEAD_DIM).transpose((0, 2, 1, 3))
        scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / math.sqrt(HEAD_DIM)) + mask
        o = (softmax(scores, -1) @ v).transpose((0, 2, 1, 3)).reshape(B, Tn, D_MODEL)
        x = x + o @ P[f"wo{l}"]
        h2 = layernorm(x, P[f"ln2_g{l}"], P[f"ln2_b{l}"])
        m = (h2 @ P[f"w1{l}"] + P[f"b1{l}"]).relu() @ P[f"w2{l}"] + P[f"b2{l}"]
        x = x + m
    x = layernorm(x, P["lnf_g"], P["lnf_b"])
    return x @ P["head_w"] + P["head_b"]


def main():
    just_time = "--time" in sys.argv
    rng = random.Random(SEED)
    npr = np.random.default_rng(SEED)

    text = build_corpus(rng)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    vocab = len(chars)
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    print(f"corpus: {len(text):,} chars | vocab: {vocab}")

    P = init_params(vocab, npr)
    n_params = sum(int(p.data.size) for p in P.values())
    print(f"transformer: d={D_MODEL} layers={N_LAYERS} heads={N_HEADS} "
          f"block={BLOCK_SIZE}")
    print(f"actual parameters: {n_params:,} (marketed as 200,000,000,000,000)")

    mask = np.triu(np.full((BLOCK_SIZE, BLOCK_SIZE), -1e9), k=1)[None, None]

    # Adam state
    m = {k: np.zeros_like(p.data) for k, p in P.items()}
    v = {k: np.zeros_like(p.data) for k, p in P.items()}
    b1, b2, eps = 0.9, 0.95, 1e-8

    def batch():
        ix = npr.integers(0, len(data) - BLOCK_SIZE - 1, BATCH)
        Xb = np.stack([data[i:i + BLOCK_SIZE] for i in ix])
        Yb = np.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])
        return Xb, Yb

    n_steps = 25 if just_time else STEPS
    t0 = time.time()
    for step in range(1, n_steps + 1):
        Xb, Yb = batch()
        for p in P.values():
            p.grad = np.zeros_like(p.data)
        logits = forward(P, Xb, mask)
        loss = cross_entropy(logits.reshape(BATCH * BLOCK_SIZE, vocab),
                             Yb.reshape(-1))
        loss.backward()

        lr = LR * step / WARMUP if step < WARMUP else \
            LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / n_steps)))
        for k, p in P.items():
            g = p.grad
            m[k] = b1 * m[k] + (1 - b1) * g
            v[k] = b2 * v[k] + (1 - b2) * g * g
            mhat = m[k] / (1 - b1 ** step)
            vhat = v[k] / (1 - b2 ** step)
            p.data -= lr * mhat / (np.sqrt(vhat) + eps)

        if step % 100 == 0 or step == 1 or just_time:
            dt = time.time() - t0
            print(f"  step {step:4d}/{n_steps}  loss {loss.data:.4f}  "
                  f"({dt / step * 1000:.0f} ms/step)", flush=True)

        # The autograd graph forms reference cycles (node <-> its _backward
        # closure). Collect them so memory stays flat instead of ballooning.
        del logits, loss
        if step % 5 == 0:
            gc.collect()

    if just_time:
        per = (time.time() - t0) / n_steps
        print(f"\n~{per * 1000:.0f} ms/step -> full {STEPS} steps "
              f"≈ {per * STEPS / 60:.1f} min")
        return

    arrays = {k: p.data.astype(np.float32) for k, p in P.items()}
    arrays["__chars__"] = np.array([ord(c) for c in chars], dtype=np.int32)
    arrays["__cfg__"] = np.array(
        [BLOCK_SIZE, D_MODEL, N_HEADS, N_LAYERS, D_FF, n_params], dtype=np.int64)
    np.savez_compressed(WEIGHTS_PATH, **arrays)
    size_mb = os.path.getsize(WEIGHTS_PATH) / 1024 / 1024
    print(f"\nsaved weights -> {WEIGHTS_PATH} ({size_mb:.1f} MB)")
    print("le chaton has attention now. it still ignores you. meow.")


if __name__ == "__main__":
    main()
