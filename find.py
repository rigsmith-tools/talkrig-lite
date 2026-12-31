# SPDX-License-Identifier: GPL-3.0-or-later
"""Finds the head and the 468 face points on a finished character: a plain picture of the mesh goes through the landmark model, the points go back onto the mesh."""
import numpy as np
from mathutils.bvhtree import BVHTree
from . import nets
from .job import tick, creep

SKIN = np.array([.86, .66, .55])


class Problem(Exception):
    """a message for the user"""


def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def tris(f, n):
    """flat polygons to triangles, plus the polygon each came from"""
    st = np.r_[0, np.cumsum(n)[:-1]]; T = []; P = []
    for k in np.unique(n):
        s = np.nonzero(n == k)[0]; q = f[st[s][:, None] + np.arange(k)]
        for i in range(1, k - 1): T.append(q[:, [0, i, i + 1]]); P.append(s)
    return np.concatenate(T), np.concatenate(P)


def vnormals(V, T):
    N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); return unit(np.stack([sum(np.bincount(T[:, i], N[:, k], len(V)) for i in range(3)) for k in range(3)], 1))


class Scene:
    """skin (kind 0) and eyes (kind 1) for pictures and rays"""
    def __init__(s, V, T, EV=None, ET=None):
        s.V, s.T, s.K = V, T, np.zeros(len(T), int)
        if EV is not None and len(EV): s.V = np.r_[V, EV]; s.T = np.r_[T, ET + len(V)]; s.K = np.r_[s.K, np.ones(len(ET), int)]
        s.tree = BVHTree.FromPolygons(s.V.tolist(), s.T.tolist(), all_triangles=True); s.vn = vnormals(s.V, s.T); s.fn = unit(np.cross(s.V[s.T[:, 1]] - s.V[s.T[:, 0]], s.V[s.T[:, 2]] - s.V[s.T[:, 0]])); s.eyes = []
        if EV is not None and len(EV):
            mid = np.median(EV[:, 0]); mid = (EV[:, 0].min() + EV[:, 0].max()) / 2
            for sg in (1, -1):
                e = EV[(EV[:, 0] - mid) * sg > 0]
                if len(e): s.eyes.append(((e.min(0) + e.max(0)) / 2, np.ptp(e[:, 0])))

    def bary(s, i, p):
        A, B, C = s.V[s.T[i]]; v0, v1, v2 = B - A, C - A, p - A; a, b, c, d, e = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; q = a * c - b * b or 1e-30; y = (c * d - b * e) / q; z = (a * e - b * d) / q; return np.array([1 - y - z, y, z])

    def picture(s, c, size, res=192):
        """from the front (-Y), slight perspective. Gives picture and hit places"""
        D = size * 4; o = np.array([c[0], c[1] - D, c[2]]); creep(); im = np.full((res, res, 3), .62); L = unit(np.array([.3, -.75, .5]))
        for y in range(res):
            tick()
            for x in range(res):
                d = unit(np.array([((x + .5) / res - .5) * size, D, -((y + .5) / res - .5) * size])); h = s.tree.ray_cast(o, d)
                if h[0] is None: continue
                p = np.array(h[0]); i = h[2]; n = s.bary(i, p) @ s.vn[s.T[i]]; n = -n if n @ d > 0 else n; col = SKIN
                if s.K[i]:
                    m = min(s.eyes, key=lambda z: np.linalg.norm(z[0] - p)); w = np.linalg.norm((p - m[0])[[0, 2]]) / m[1]; col = np.array([.02] * 3) if w < .1 else np.array([.25, .16, .1]) if w < .24 else np.array([.93, .93, .95])
                im[y, x] = col * (.38 + .62 * max(0, n @ L) / max(np.linalg.norm(n), 1e-9))
        return np.clip(im, 0, 1) ** (1 / 1.6)

    def shoot(s, c, size, px, py, res=192):
        D = size * 4; o = np.array([c[0], c[1] - D, c[2]]); d = unit(np.array([(px / res - .5) * size, D, -(py / res - .5) * size])); h = s.tree.ray_cast(o, d); return (np.array(h[0]), h[2]) if h[0] is not None else None


def head_box(V, T):
    """from the top down: the widest place is the head, the first clear narrowing below is the neck. Works for a body and for a head alone"""
    top = V[:, 2].max(); H = top - V[:, 2].min(); W = np.ptp(V[:, 0]); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); a, b = V[E[:, 0]], V[E[:, 1]]; st = H / 240; zs = top - st * np.arange(1, 220); w = np.zeros(len(zs)); cx = np.zeros(len(zs))
    for i, z in enumerate(zs):
        k = (a[:, 2] > z) != (b[:, 2] > z)
        if not k.any(): continue
        t = ((z - a[k, 2]) / (b[k, 2] - a[k, 2]))[:, None]; x = np.sort((a[k] + (b[k] - a[k]) * t)[:, 0]); w[i] = x[-1] - x[0]; cx[i] = (x[0] + x[-1]) / 2
    mx = 0
    for i in range(3, len(zs) - 4):
        mx = max(mx, w[i])
        if w[i] < .74 * mx and top - zs[i] > .45 * mx and w[i] <= w[i + 1:i + 5].min(): return zs[i], top, mx, cx[i]
    return V[:, 2].min(), top, mx, float(np.median(cx))


def face_points(V, T, EV=None, ET=None, quick=False):
    """468 points of the face as places on the skin"""
    nz, top, w, cx = head_box(V, T); hh = top - nz; k = V[:, 2] > nz - .25 * hh; keep = k[T].all(1); S = Scene(V, T[keep], EV, ET); hv = V[V[:, 2] > nz + .15 * hh]; cy = hv[:, 1].mean(); best = None
    for sc, dz in ((1.15, .55), (1., .6), (1.3, .55), (.85, .65)):
        c = np.array([cx, cy, top - hh * dz]); sz = hh * sc; o = nets.run('face', S.picture(c, sz)); q = (float(o[1][0]), c, sz, o[0].reshape(-1, 3)[:, :2])
        if best is None or q[0] > best[0]: best = q
        if quick and best[0] > 8: break
    score, c, sz, P = best; acc = []
    for f in ((1.45,) if quick else (1.45, 1.6, 1.3)):      # closer, three times, middle of the three
        lo, hi = P.min(0), P.max(0); m = (lo + hi) / 2; c2 = c + np.array([(m[0] / 192 - .5) * sz, 0, -(m[1] / 192 - .5) * sz]); s2 = max(hi - lo) / 192 * sz * f; o = nets.run('face', S.picture(c2, s2)); a = float(o[1][0])
        if a > .3: q = o[0].reshape(-1, 3)[:, :2]; acc.append(np.c_[c2[0] + (q[:, 0] / 192 - .5) * s2, c2[2] - (q[:, 1] / 192 - .5) * s2]); score = max(score, a)
    if not acc: acc = [np.c_[c[0] + (P[:, 0] / 192 - .5) * sz, c[2] - (P[:, 1] / 192 - .5) * sz]]
    xz = np.median(acc, 0); s3 = sz; pts = np.full((468, 3), np.nan); c3 = np.array([xz[:, 0].mean(), c[1], xz[:, 1].mean()])
    for i in range(468):
        tick()
        h = S.shoot(c3, s3, ((xz[i, 0] - c3[0]) / s3 + .5) * 192, (-(xz[i, 1] - c3[2]) / s3 + .5) * 192)
        if h is not None and h[0][2] > nz - .1 * hh and h[0][1] < cy + .25 * hh: pts[i] = h[0]
    return dict(xz=xz, face=pts, score=score, neck=nz, top=top, headw=w, cx=cx, scene=S, spread=float(np.nanmean(np.std(acc, 0))) / hh)
