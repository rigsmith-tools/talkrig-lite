# SPDX-License-Identifier: GPL-3.0-or-later
"""52 face shapes on a finished character. The character is carried into the template's space, point by point it picks up the template's motion,
then lids run round the eyeball and lips are treated on the character's own edges."""
import json
import os
import numpy as np
from collections import defaultdict
from mathutils.bvhtree import BVHTree
from .job import tick
from .find import unit, tris, vnormals, face_points, Problem

EYE_LM = {'L': [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249], 'R': [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]}
BROW_LM = {'L': [276, 283, 282, 295, 285, 300, 293, 334, 296, 336], 'R': [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]}
MOUTH_IN = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIPS = sorted({61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 95, 88, 178, 87, 14, 317, 402, 318, 324} | set(MOUTH_IN))


def edges(T):
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); return np.unique(e, axis=0, return_counts=True)


class Graph:
    """neighbours of every point, for smoothing along the skin"""
    def __init__(s, n, E): s.n = n; s.e = np.r_[E, E[:, ::-1]]; s.d = np.maximum(np.bincount(s.e[:, 0], minlength=n), 1)
    def mean(s, X): X = X.reshape(s.n, -1); return np.stack([np.bincount(s.e[:, 0], X[s.e[:, 1], k], s.n) for k in range(X.shape[1])], 1) / s.d[:, None]
    def smooth(s, X, w, it):
        sh = X.shape; X = X.reshape(s.n, -1).copy()
        for _ in range(it): X += w[:, None] * (s.mean(X) - X)
        return X.reshape(sh)


class Tpl: pass


_T = None


def template():
    global _T
    if _T is not None: return _T
    z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'template.npz')); t = Tpl()
    for k in ('V', 'F', 'K', 'free', 'sock', 'face', 'face_ok', 'conL', 'conR', 'neck_z', 'top', 'H'): setattr(t, k, z[k])
    t.keys = [str(k) for k in z['keys']]; t.K = t.K.astype('f8'); t.neck_z = float(t.neck_z); head = t.V[:, 2] > t.neck_z - .06; q = t.F[head[t.F].all(1)]; u, i = np.unique(q, return_inverse=True); q = i.reshape(-1, 4)
    t.V = t.V[u].astype('f8'); t.K = t.K[:, u]; t.free = t.free[u]; t.sock = t.sock[u]; t.T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); t.n = len(u); E, _ = edges(t.T); t.g = Graph(t.n, E)
    k = ~t.free[t.T].any(1); tr = BVHTree.FromPolygons(t.V.tolist(), t.T[k].tolist(), all_triangles=True); t.seam = lip_line_by_fold(tr, t.face, float(t.H)); c = t.seam; t.lab = lip_label(t.V, E, c, float(t.H), np.linalg.norm(t.V - c.mean(0), axis=1) < .06); t.scale = float(t.H)
    t.tree = {}
    for lab in (1, -1):
        for inner in (0, 1): f = t.T[~(t.lab[t.T] == -lab).any(1) & ((~t.free[t.T].any(1) & (t.sock[t.T] == 0).any(1)) if not inner else True)]; t.tree[lab, inner] = (BVHTree.FromPolygons(t.V.tolist(), f.tolist(), all_triangles=True), f)
    _T = t; return t


def lip_line_by_fold(tree, face, H, n=41):
    """where closed lips meet: in every column over the mouth the place where the surface folds in deepest"""
    P = face[MOUTH_IN]; P = P[~np.isnan(P[:, 0])]; P = P[np.argsort(P[:, 0])]; w = np.ptp(P[:, 0]); xs = np.linspace(P[0, 0] - .18 * w, P[-1, 0] + .18 * w, 57); hw = .24 * w; zs = np.linspace(-hw, hw, 65); h = 5; y0 = np.nanmin(P[:, 1]) - .1 * H; S = []
    for x in xs:
        z0 = np.interp(x, P[:, 0], P[:, 2]); y = np.full(65, np.nan)
        for i, dz in enumerate(zs):
            g = tree.ray_cast([x, y0, z0 + dz], (0, 1, 0), .3 * H)
            if g[0] is not None: y[i] = g[0][1]
        s = np.full(65, -9.); s[h:-h] = y[h:-h] - (y[:-2 * h] + y[2 * h:]) / 2; s = np.where(np.isnan(s), -9, s); i = int(np.argmax(s - .0003 * H * (zs / hw) ** 2)); S.append([x, y[i - h] if i >= h else np.nan, z0 + zs[i], s[i]])
    S = np.array(S); mid = 28; ok = S[:, 3] > max(.00012 * H, .3 * np.median(S[mid - 10:mid + 11, 3]))
    if not ok[mid - 3:mid + 4].any(): return None
    z = S[:, 2].copy()
    for i in range(len(z)): a = slice(max(0, i - 3), i + 4); k = ok[a]; z[i] = np.median(S[a, 2][k]) if k.any() else z[i]
    ok &= abs(S[:, 2] - z) < .0035 * H; m = min((i for i in range(len(ok)) if ok[i]), key=lambda i: abs(i - mid)); a = b = m
    while a > 0 and ok[max(0, a - 3):a].any(): a -= 1
    while b < len(ok) - 1 and ok[b + 1:b + 4].any(): b += 1
    if b - a < 14: return None
    x = np.linspace(xs[a], xs[b], n); zz = np.interp(x, xs[ok], z[ok]); yy = np.interp(x, xs[ok], S[ok, 1]); k = np.array([.25, .5, .25])
    for _ in range(3): zz[1:-1] = np.convolve(zz, k, 'valid'); yy[1:-1] = np.convolve(yy, k, 'valid')
    return np.stack([x, yy, zz], 1)


def loops(E):
    """closed or open chains of an edge set, as lists of points"""
    nb = defaultdict(list)
    for a, b in E.tolist(): nb[a].append(b); nb[b].append(a)
    seen = set(); out = []
    for s in nb:
        if s in seen: continue
        st = [s]; c = []; seen.add(s)
        while st:
            a = st.pop(); c.append(a)
            for b in nb[a]:
                if b not in seen: seen.add(b); st.append(b)
        out.append(c)
    return out


def hidden(V, T, tree, H, near):
    """points nobody can see from the front half: inside of the mouth, of the lids, of the nose"""
    rng = np.random.default_rng(5); D = unit(rng.normal(size=(60, 3)) * [1, .6, 1] - [0, .8, 0]); D = D[D[:, 1] < -.15]; N = vnormals(V, T); h = np.zeros(len(V), bool)
    for i in np.nonzero(near)[0]:
        tick(); p = V[i] + N[i] * 2e-4 * H; d = D[D @ N[i] > .05]; g = 0
        for k in d:
            if tree.ray_cast(p, k, .4 * H)[0] is None:
                g += 1
                if g > 1: break
        h[i] = g < 2
    return h


def lip_label(V, E, seam, H, near, slit=None, known=None):
    """1 = belongs to the upper lip side, -1 = lower, 0 = away from the mouth. Grown along the skin, so close lips don't get mixed up"""
    import heapq
    lab = np.zeros(len(V), int); c = V[:, 2] - np.interp(V[:, 0], seam[:, 0], seam[:, 2]); inx = (V[:, 0] > seam[0, 0]) & (V[:, 0] < seam[-1, 0]); front = V[:, 1] < seam[:, 1].max() + .012 * H / 1.7; nb = defaultdict(list)
    for a, b in E.tolist():
        if near[a] and near[b]: l = np.linalg.norm(V[a] - V[b]); nb[a].append((b, l)); nb[b].append((a, l))
    seed = near & front & (abs(c) > .0035 * H / 1.7)
    if slit is not None: seed &= ~slit
    q = [(0., int(i), 1 if c[i] > 0 else -1) for i in np.nonzero(seed & ((known == 0) if known is not None else True))[0]] + ([(-1., int(i), int(known[i])) for i in np.nonzero(known)[0]] if known is not None else []); heapq.heapify(q); done = np.zeros(len(V), bool)
    while q:
        d, i, s = heapq.heappop(q); tick()
        if done[i]: continue
        done[i] = True; lab[i] = s
        for j, l in nb[i]:
            if not done[j]: heapq.heappush(q, (d + l, j, s))
    left = near & ~done; lab[left] = np.where(c[left] > 0, 1, -1); return lab


def mouth_line(V, T, E, cnt, tree, face, H, near_h=None):
    """the line between the lips. From an open edge, else from the rim of the mouth bag, else from the fold of closed skin. Gives (line, kind)"""
    P = face[MOUTH_IN]; P = P[~np.isnan(P[:, 0])]; c = P.mean(0); w = np.ptp(P[:, 0]); near = np.linalg.norm((V - c) * [1, .35, 1], axis=1) < 1.1 * w; used = np.zeros(len(V), bool); used[T.ravel()] = True; near &= used; best = None
    def line(ids, kind):
        nonlocal best
        X = V[ids]; X = X[X[:, 1] < X[:, 1].min() + .5 * max(np.ptp(X[:, 0]), 1e-9)]; ex = np.ptp(X[:, 0])
        if not .28 * w < ex < 1.7 * w or np.linalg.norm((X.mean(0) - c)[[0, 2]]) > .55 * w or len(X) < 6: return
        x = np.linspace(X[:, 0].min(), X[:, 0].max(), 41); o = []
        for q in x:
            d = abs(X[:, 0] - q); k = d < max(np.sort(d)[min(3, len(d) - 1)] * 1.01, ex * .06); o.append([q, X[k, 1].min(), (X[k, 2].min() + X[k, 2].max()) / 2])
        o = np.array(o); k = np.array([.25, .5, .25])
        for _ in range(2): o[1:-1, 1:] = np.stack([np.convolve(o[:, j], k, 'valid') for j in (1, 2)], 1)
        s = abs(np.log(ex / w)) + np.linalg.norm((X.mean(0) - c)[[0, 2]]) / w
        if best is None or s < best[0]: best = (s, o, kind, X)
    b = E[(cnt == 1) & near[E].all(1)]
    for l in loops(b):
        if len(l) > 7: line(l, 'open')
    h = hidden(V, T, tree, H, near)
    if best is None or best[0] > .8:
        he = E[h[E].all(1)]; rim = E[h[E].sum(1) == 1]
        for l in loops(he):
            s = np.zeros(len(V), bool); s[l] = True; r = rim[s[rim].any(1)]; r = np.unique(r[~h[r]] if len(r) else r)
            if len(l) > 5 and len(r) > 5: line(r, 'bag')
    if best is not None: return best[1], best[2], h
    s = lip_line_by_fold(tree, face, H); return s, 'closed', h


class TPS:
    """smooth map through given pairs of places"""
    def __init__(s, P, Q, w, lam):
        s.P = P; n = len(P); K = np.linalg.norm(P[:, None] - P[None], axis=2); A = np.zeros((n + 4, n + 4)); A[:n, :n] = K - np.diag(lam / w); L = np.c_[np.ones(n), P]; A[:n, n:] = L; A[n:, :n] = L.T; s.C = np.linalg.solve(A + np.diag(np.r_[np.zeros(n), np.full(4, 1e-12)]), np.r_[Q, np.zeros((4, 3))])
    def __call__(s, X):
        o = np.empty((len(X), 3))
        for a in range(0, len(X), 4000): x = X[a:a + 4000]; o[a:a + 4000] = np.linalg.norm(x[:, None] - s.P[None], axis=2) @ s.C[:-4] + np.c_[np.ones(len(x)), x] @ s.C[-4:]
        return o
    def jac(s, X):
        o = np.empty((len(X), 3, 3))
        for a in range(0, len(X), 2000): x = X[a:a + 2000]; d = x[:, None] - s.P[None]; d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-9); o[a:a + 2000] = np.einsum('nkd,kc->ncd', d, s.C[:-4]) + s.C[-3:].T[None]
        return o


def eye_edge(S, face, side, H, has_eyes, res=90, n=48):
    """edge of the eye opening from the front, 48 places from the inner corner over the top"""
    P = face[EYE_LM[side]]; P = P[~np.isnan(P[:, 0])]; c = (P.min(0) + P.max(0)) / 2
    if has_eyes: e = min(S.eyes, key=lambda z: np.linalg.norm((z[0] - c)[[0, 2]])); r = max(np.ptp(P[:, 0]) * 1.1, e[1] * .75); c = np.array([e[0][0], c[1], e[0][2]]) if np.linalg.norm((e[0] - c)[[0, 2]]) < .8 * e[1] else c
    else: return None
    g = (np.arange(res) + .5) / res * 2 - 1; m = np.zeros((res, res), bool); y0 = c[1] - 8 * r; dep = np.full((res, res), np.nan)
    for a in range(res):
        tick()
        for b in range(res):
            h = S.tree.ray_cast([c[0] + g[b] * r, y0, c[2] + g[a] * r], (0, 1, 0), 20 * r)
            if h[0] is not None: m[a, b] = S.K[h[2]] == 1; dep[a, b] = h[0][1]
    # biggest connected piece
    left = m.copy(); best = None
    while left.any():
        st = [tuple(np.argwhere(left)[0])]; q = np.zeros_like(m); q[st[0]] = True; left[st[0]] = False
        while st:
            a, b = st.pop()
            for u, v in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= u < res and 0 <= v < res and left[u, v]: left[u, v] = False; q[u, v] = True; st.append((u, v))
        if best is None or q.sum() > best.sum(): best = q
    if best is None or best.sum() < 40: return None
    a, b = np.nonzero(best); X = np.stack([b, a], 1).astype(float); k = X.mean(0); sg = 1 if side == 'R' else -1; out = []
    for i in range(n):       # inner corner = towards the nose, then over the top
        t = 2 * np.pi * i / n; d = np.array([np.cos(t) * sg, np.sin(t)]); q = 0
        for l in np.arange(0, res, .33):
            u = k + d * l; ui = np.round(u).astype(int)
            if not (0 <= ui).all() or not (ui < res).all(): break
            if best[ui[1], ui[0]]: q = l
        p = None
        for l in np.arange(q + .6, q + 4, .5):
            u = k + d * l; ui = np.round(u).astype(int)
            if (0 <= ui).all() and (ui < res).all() and not best[ui[1], ui[0]] and not np.isnan(dep[ui[1], ui[0]]): p = dep[ui[1], ui[0]]; break
        u = k + d * (q + .5); out.append([c[0] + ((u[0] + .5) / res * 2 - 1) * r, p if p is not None else np.nan, c[2] + ((u[1] + .5) / res * 2 - 1) * r])
    o = np.array(out); y = np.nanmedian(o[:, 1]); bad = np.isnan(o[:, 1]) | (abs(o[:, 1] - y) > .02 * H); o[bad, 1] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], o[~bad, 1]) if (~bad).any() else c[1]; return o
