# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs the three landmark models with numpy alone. The model files come from MediaPipe (Apache 2.0), see data/NOTICE.txt."""
import json
import os
import numpy as np
from .job import tick

_cache = {}


def _act(x, a):
    if a == 1: return np.maximum(x, 0)
    if a == 3: return np.clip(x, 0, 6)
    return x


def _pads(h, w, kh, kw, s, same):
    if not same: return (0, 0), (0, 0)
    ph = max((-(-h // s) - 1) * s + kh - h, 0); pw = max((-(-w // s) - 1) * s + kw - w, 0)
    return (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)


def _windows(x, kh, kw, s, same, fill=0.0):
    p = _pads(x.shape[0], x.shape[1], kh, kw, s, same)
    if any(map(any, p)): x = np.pad(x, (*p, (0, 0)), constant_values=fill)
    return np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))[::s, ::s]      # H W C kh kw


def _conv(x, k, b, s, same, act):
    n, kh, kw, c = k.shape
    if kh == kw == 1 and s == 1: y = x @ k.reshape(n, c).T
    else:
        v = _windows(x, kh, kw, s, same); H, Wd = v.shape[:2]
        y = v.transpose(0, 1, 3, 4, 2).reshape(H * Wd, -1) @ k.reshape(n, -1).T; y = y.reshape(H, Wd, n)
    return _act(y + b, act)


def _depth(x, k, b, s, same, act):
    _, kh, kw, c = k.shape; p = _pads(x.shape[0], x.shape[1], kh, kw, s, same); x = np.pad(x, (*p, (0, 0)))
    H = (x.shape[0] - kh) // s + 1; Wd = (x.shape[1] - kw) // s + 1; y = np.zeros((H, Wd, c), 'f4')
    for i in range(kh):
        for j in range(kw): y += x[i:i + (H - 1) * s + 1:s, j:j + (Wd - 1) * s + 1:s] * k[0, i, j]
    return _act(y + b, act)


def _resize(x, size, ac, hp):
    H, Wd = map(int, size); h, w, _ = x.shape
    def ax(n, m):
        if ac and n > 1: f = np.arange(n) * ((m - 1) / (n - 1))
        elif hp: f = (np.arange(n) + .5) * m / n - .5
        else: f = np.arange(n) * (m / n)
        f = np.clip(f, 0, m - 1); a = np.floor(f).astype(int); return a, np.minimum(a + 1, m - 1), (f - a).astype('f4')
    a, b, f = ax(H, h); c, d, g = ax(Wd, w); f = f[:, None, None]; g = g[None, :, None]
    t = x[a] * (1 - f) + x[b] * f; return t[:, c] * (1 - g) + t[:, d] * g


def run(name, img):
    """img: H x W x 3, 0..1. Gives the model's outputs in order."""
    if name not in _cache:
        with np.load(os.path.join(os.path.dirname(__file__), 'data', name + '.npz')) as z:
            _cache[name] = json.loads(str(z['_prog'])), {int(k): (z[k].astype('f4') if z[k].dtype == np.float16 else z[k]) for k in z.files if k != '_prog'}
    prog, W = _cache[name]; T = {prog['inp']: np.asarray(img, 'f4')}; last = {}
    for i, (_, I, _, _) in enumerate(prog['ops']):
        for a in I: last[a] = i
    g = lambda i: T[i] if i in T else W[i]
    for i, (op, I, O, p) in enumerate(prog['ops']):
        x = g(I[0]); tick()
        if op == 'CONV_2D': y = _conv(x, g(I[1]), g(I[2]), p['s'], p['same'], p['act'])
        elif op == 'DEPTHWISE_CONV_2D': y = _depth(x, g(I[1]), g(I[2]), p['s'], p['same'], p['act'])
        elif op == 'PRELU': y = np.where(x < 0, x * g(I[1]), x)
        elif op == 'ADD': y = _act(x + g(I[1]), p['act'])
        elif op == 'MAX_POOL_2D': y = _windows(x, p['k'], p['k'], p['s'], p['same'], -np.inf).max((-1, -2))
        elif op == 'PAD': y = np.pad(x, [tuple(map(int, q)) for q in g(I[1])[1:]])
        elif op == 'RESIZE_BILINEAR': y = _resize(x, g(I[1]), p['ac'], p['hp'])
        elif op == 'MEAN': y = x.mean((0, 1))
        elif op == 'FULLY_CONNECTED': y = _act(x.reshape(-1) @ g(I[1]).T + (g(I[2]) if len(I) > 2 and I[2] >= 0 else 0), p['act'])
        elif op == 'LOGISTIC': y = 1 / (1 + np.exp(-x))
        elif op == 'RESHAPE': y = x.reshape([int(q) for q in g(I[1])][1:] if len(I) > 1 else -1)
        else: raise RuntimeError(op)
        T[O] = y.astype('f4', copy=False)
        for a in I:
            if last.get(a) == i and a in T and a not in prog['out']: del T[a]
    return [T[o].reshape(-1) for o in prog['out']]
