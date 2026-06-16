#!/usr/bin/env python3
"""
autograd.py — a tiny reverse-mode autograd over numpy. 🐈

Just enough ops to define and train a real transformer: broadcasting add/mul,
batched matmul, sum, exp, log, pow, relu, embedding gather, reshape, transpose.
Used only for training (train.py). Inference (model.py) is a plain numpy forward.

Gradient-checked in __main__.
"""

from __future__ import annotations

import numpy as np


def _unbroadcast(grad, shape):
    """Sum `grad` down to `shape` (reverses numpy broadcasting)."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class T:
    """A node in the computation graph wrapping an ndarray."""

    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None                      # lazily allocated on first use
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def _acc(self, g):
        """Accumulate a gradient contribution (allocating lazily)."""
        self.grad = g if self.grad is None else self.grad + g

    @property
    def shape(self):
        return self.data.shape

    # -- elementwise ----------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, T) else T(np.asarray(other, float))
        out = T(self.data + other.data, (self, other), "+")

        def _bw():
            self._acc(_unbroadcast(out.grad, self.shape))
            other._acc(_unbroadcast(out.grad, other.shape))
        out._backward = _bw
        return out

    def __mul__(self, other):
        other = other if isinstance(other, T) else T(np.asarray(other, float))
        out = T(self.data * other.data, (self, other), "*")

        def _bw():
            self._acc(_unbroadcast(out.grad * other.data, self.shape))
            other._acc(_unbroadcast(out.grad * self.data, other.shape))
        out._backward = _bw
        return out

    def __sub__(self, other):
        return self + (other * -1.0 if isinstance(other, T) else -other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __matmul__(self, other):
        out = T(self.data @ other.data, (self, other), "@")

        def _bw():
            ga = out.grad @ np.swapaxes(other.data, -1, -2)
            gb = np.swapaxes(self.data, -1, -2) @ out.grad
            self._acc(_unbroadcast(ga, self.shape))
            other._acc(_unbroadcast(gb, other.shape))
        out._backward = _bw
        return out

    def pow(self, n):
        out = T(self.data ** n, (self,), f"**{n}")

        def _bw():
            self._acc(out.grad * (n * self.data ** (n - 1)))
        out._backward = _bw
        return out

    def exp(self):
        out = T(np.exp(self.data), (self,), "exp")

        def _bw():
            self._acc(out.grad * out.data)
        out._backward = _bw
        return out

    def log(self):
        out = T(np.log(self.data), (self,), "log")

        def _bw():
            self._acc(out.grad / self.data)
        out._backward = _bw
        return out

    def relu(self):
        out = T(np.maximum(0.0, self.data), (self,), "relu")

        def _bw():
            self._acc(out.grad * (self.data > 0))
        out._backward = _bw
        return out

    # -- shape / reduce -------------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = T(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _bw():
            g = out.grad
            if not keepdims and axis is not None:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape).copy())
        out._backward = _bw
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def reshape(self, *shape):
        out = T(self.data.reshape(*shape), (self,), "reshape")

        def _bw():
            self._acc(out.grad.reshape(self.shape))
        out._backward = _bw
        return out

    def transpose(self, axes):
        out = T(self.data.transpose(axes), (self,), "T")
        inv = np.argsort(axes)

        def _bw():
            self._acc(out.grad.transpose(inv))
        out._backward = _bw
        return out

    def gather_rows(self, idx):
        """self is (V, d); idx is an int array of any shape -> (*idx, d)."""
        idx = np.asarray(idx)
        out = T(self.data[idx], (self,), "gather")

        def _bw():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            np.add.at(self.grad, idx, out.grad)
        out._backward = _bw
        return out

    # -- backprop -------------------------------------------------------------
    def backward(self):
        topo, seen = [], set()

        def build(v):
            if v not in seen:
                seen.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


# -- helpers built from primitives --------------------------------------------
def softmax(x: T, axis=-1) -> T:
    m = np.max(x.data, axis=axis, keepdims=True)   # constant, detached
    e = (x + (-m)).exp()
    s = e.sum(axis=axis, keepdims=True)
    return e * s.pow(-1)


def cross_entropy(logits: T, targets) -> T:
    """logits (N, V), targets int (N,). Returns scalar mean NLL."""
    n, v = logits.shape
    m = np.max(logits.data, axis=-1, keepdims=True)
    lse = (logits + (-m)).exp().sum(axis=-1, keepdims=True).log() + T(m)
    log_probs = logits - lse
    onehot = np.zeros((n, v))
    onehot[np.arange(n), targets] = 1.0
    return (log_probs * T(onehot)).sum() * (-1.0 / n)


def layernorm(x: T, g: T, b: T, eps=1e-5) -> T:
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = (var + eps).pow(-0.5)
    return xc * inv * g + b


if __name__ == "__main__":
    # Gradient check: compare analytic grads to numerical finite differences.
    rng = np.random.default_rng(0)

    def numgrad(f, x, eps=1e-6):
        g = np.zeros_like(x)
        it = np.nditer(x, flags=["multi_index"])
        while not it.finished:
            i = it.multi_index
            old = x[i]
            x[i] = old + eps; a = f()
            x[i] = old - eps; b = f()
            x[i] = old
            g[i] = (a - b) / (2 * eps)
            it.iternext()
        return g

    A = rng.normal(size=(4, 5))
    W = rng.normal(size=(5, 3))
    tgt = rng.integers(0, 3, size=4)

    def make():
        ta, tw = T(A), T(W)
        h = (ta @ tw).relu()
        loss = cross_entropy(h, tgt)
        return ta, tw, loss

    ta, tw, loss = make()
    loss.backward()

    def f_a():
        return make()[2].data
    nA = numgrad(lambda: cross_entropy((T(A) @ T(W)).relu(), tgt).data, A)
    nW = numgrad(lambda: cross_entropy((T(A) @ T(W)).relu(), tgt).data, W)
    print("max grad err A:", np.abs(ta.grad - nA).max())
    print("max grad err W:", np.abs(tw.grad - nW).max())

    # layernorm + softmax check
    X = rng.normal(size=(3, 6)); G = rng.normal(size=(6,)); B = rng.normal(size=(6,))
    tx = T(X)
    out = softmax(layernorm(tx, T(G), T(B)), -1).sum()
    out.backward()
    nX = numgrad(lambda: softmax(layernorm(T(X), T(G), T(B)), -1).sum().data, X)
    print("max grad err layernorm+softmax:", np.abs(tx.grad - nX).max())
