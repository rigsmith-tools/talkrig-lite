# SPDX-License-Identifier: GPL-3.0-or-later
"""Setup by itself: every loose piece of a character gets a role."""
import re
import numpy as np
from mathutils.bvhtree import BVHTree
from .find import Scene, face_points, tris, Problem
from .job import tick, reached
from .face import template, EYE_LM, BROW_LM, MOUTH_IN, edges

ROLES = ['NONE', 'SKIN', 'EYE', 'TEETH_UP', 'TEETH_LOW', 'TONGUE', 'BROW', 'LASH', 'FOLLOW', 'HEAD']
R = {r: i for i, r in enumerate(ROLES)}
HINT = [('LASH', r'lash|eyeline'), ('BROW', r'brow'), ('TEETH', r'teeth|tooth|gum|denture'), ('TONGUE', r'tongue'), ('EYE', r'\beye|eye(ball|iris|white|high|left|right|s\b|\b|_)|iris|sclera|cornea|pupil'), ('FOLLOW', r'beard|mustache|moustache|stubble'), ('HEAD', r'hair|hat|helmet|glasses|headwear|horn|earring')]


def hint(name):
    n = name.lower()
    for r, p in HINT:
        if re.search(p, n): return r
    return None


def weld(V, e):
    """points at the same place count as one: imported files split the skin along texture seams"""
    k = np.round(V / e).astype(np.int64); _, f, i = np.unique(k, axis=0, return_index=True, return_inverse=True); return f, i.ravel()


def pieces(n, T):
    p = np.arange(n)
    while True:
        q = p.copy(); m = q[T].min(1)
        for k in range(3): np.minimum.at(q, T[:, k], m)
        q = q[q]
        if (q == p).all(): break
        p = q
    return np.unique(p, return_inverse=True)[1].ravel()


class Piece:
    """one loose piece: V, T in the character's space, obj = number of its object, idx = its points there"""
    def __init__(s, V, T, obj, idx, name, mat): s.V, s.T, s.obj, s.idx, s.name, s.mat = V, T, obj, idx, name, mat; s.role = 'NONE'; s.split = None; s.lo, s.hi = V.min(0), V.max(0); s.c = (s.lo + s.hi) / 2; s.size = s.hi - s.lo
    def area(s): return .5 * np.linalg.norm(np.cross(s.V[s.T[:, 1]] - s.V[s.T[:, 0]], s.V[s.T[:, 2]] - s.V[s.T[:, 0]]), axis=1).sum()


def cut_up(meshes):
    """meshes: list of (V, T, triangle material numbers, object name, material names). All loose pieces"""
    out = []
    H = max(np.ptp(np.concatenate([m[0] for m in meshes]), axis=0))
    for k, (V, T, M, name, mats) in enumerate(meshes):
        tick()
        if not len(T): continue
        f, inv = weld(V, 2e-6 * H); W = V[f]; t = inv[T]; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); t = t[ok]; m = np.asarray(M)[ok]; p = pieces(len(W), t); order = np.argsort(p[t[:, 0]], kind='stable'); lab = p[t[:, 0]][order]; st = np.nonzero(np.r_[True, lab[1:] != lab[:-1], True])[0]
        hints = np.array([ROLES.index({'TEETH': 'TEETH_UP'}.get(hint(x), hint(x) or 'NONE')) for x in mats] or [0]); chunks = []
        for a, b in zip(st[:-1], st[1:]):       # eyes or teeth painted as their own material on the same skin become pieces too
            o_ = order[a:b]; hh = hints[np.clip(m[o_], 0, len(hints) - 1)]
            for v in np.unique(hh): chunks.append(o_[hh == v])
        for o_ in chunks:
            tick(); q = t[o_]; u, i = np.unique(q, return_inverse=True); mm = np.bincount(m[o_]).argmax(); P = Piece(W[u], i.reshape(-1, 3), k, u, name, mats[mm] if mm < len(mats) else ''); P.weld = inv; out.append(P)
    return out


def join(L):
    n = 0; V = []; T = []
    for p in L: V.append(p.V); T.append(p.T + n); n += len(p.V)
    return (np.concatenate(V), np.concatenate(T)) if L else (np.zeros((0, 3)), np.zeros((0, 3), int))


def sort_out(P, log=lambda *a: None):
    """gives every piece its role. Returns the face points of the character"""
    V, T = join(P); own = np.concatenate([np.full(len(p.T), i) for i, p in enumerate(P)]); best = None; big = [p for p in P if len(p.V) > 60]
    named = [p for p in big if hint(p.name + ' ' + p.mat) is None]
    tries = ([named] if named and len(named) < len(P) else []) + [P]
    top = [p for p in named or big if p.hi[2] > V[:, 2].max() - .3 * np.ptp(V[:, 2])]
    tries += [[p] for p in sorted(top, key=lambda p: -p.area())[:4]]
    for i_, L in enumerate(tries):
        reached(.1 * i_); v, t = join(L)
        try: d = face_points(v, t, quick=True)
        except Exception: continue
        f = d['face']; ok = ~np.isnan(f[:, 0])
        if ok.sum() < 250: continue
        tr = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True); ids = np.concatenate([np.full(len(p.T), P.index(p)) for p in L]); core = [i for i in (1, 4, 5, 195, 197, 50, 280, 205, 425, 152, 199, 175, 118, 347) if ok[i]]; vote = np.bincount([ids[tr.find_nearest(f[i])[2]] for i in core], minlength=len(P)); s = d['score'] * vote.max() / max(len(core), 1)
        if best is None or s > best[0]: best = (s, int(vote.argmax()), d)
        if s > 7: break
    if best is None or best[0] < 2: raise Problem("I can't find a face. The character must look to the front (-Y), and nothing may cover the face.")
    skin = P[best[1]]; skin.role = 'SKIN'; reached(.3); d = face_points(skin.V, skin.T); reached(.7); f = d['face']; ok = template().face_ok & ~np.isnan(f[:, 0])
    if ok.sum() < 200: d = best[2]; f = d['face']; ok = template().face_ok & ~np.isnan(f[:, 0])
    t = template(); s = np.linalg.norm(f[ok] - f[ok].mean(0)) / np.linalg.norm(t.face[ok] - t.face[ok].mean(0)); k = 1 / s; st = BVHTree.FromPolygons(skin.V.tolist(), skin.T.tolist(), all_triangles=True); lip = np.nanmean(f[MOUTH_IN], 0); eyes = {}
    for q in 'LR':       # through an open eye hole the ray hits the back of the head: take the depth of the skin round it
        y = np.nanmedian(f[BROW_LM[q]][:, 1]) + .006 / k; g = d['xz'][EYE_LM[q]]; eyes[q] = np.c_[g[:, 0], np.full(len(g), y), g[:, 1]]
    brow = {q: np.nanmean(f[BROW_LM[q]], 0) for q in 'LR'}; nose = f[1] if not np.isnan(f[1, 0]) else f[4]
    for i_, p in enumerate(P):
        reached(.7 + .3 * i_ / len(P))
        if p is skin: continue
        h = hint(p.mat) or hint(p.name); c = p.c; z = p.size * k
        if p.hi[2] < d['neck'] - .1 / k or np.linalg.norm((c - f[ok].mean(0)) * k) > .35: p.role = 'NONE'; continue
        done = False
        for q in 'LR':
            E = eyes[q]; m = E.mean(0); w = np.ptp(E[:, 0]); dx = (c - m) / w
            if abs(dx[0]) < .95 and abs(dx[2]) < 1.7 and z[0] < .085 and z[2] < .085 and c[1] < m[1] + 1.6 * w:
                ins = np.mean((((p.V - m)[:, [0, 2]] / [.62 * w, .42 * w]) ** 2).sum(1) < 1); up = p.c[2] - (E[:, 2].max()); bz = brow[q][2] - E[:, 2].max(); solid = p.size[2] > .45 * p.size[0] and p.size[0] > .35 * w
                strip = p.size[2] < .4 * p.size[0] and p.size[0] > .55 * w and p.c[2] > m[2] or p.size[2] < .5 * p.size[0] and p.lo[2] > E[:, 2].max() + .1 * w
                if p.hi[1] < np.median(E[:, 1]) - .12 * w and h not in ('BROW', 'LASH', 'EYE') and p.size[0] > .5 * w and not strip: p.role = 'HEAD'      # glasses
                elif h in ('BROW', 'LASH'): p.role = h
                elif strip: p.role = 'BROW' if up > .5 * bz else 'LASH'
                elif p.size[2] < .5 * p.size[0] and p.c[2] > m[2] and np.median([st.find_nearest(x)[3] or 9 for x in p.V[::max(1, len(p.V) // 40)]]) * k < .003: p.role = 'LASH'
                elif ins > (.12 if h == 'EYE' else .5) or solid and abs(dx[0]) < .4 and abs(dx[2]) < .45: p.role = 'EYE'
                elif up > .5 * bz: p.role = 'BROW'
                else: p.role = 'LASH'
                done = True; break
        if done: continue
        if h in ('LASH', 'BROW') and abs(c[2] - eyes['L'][:, 2].mean()) * k < .07 and p.lo[1] < lip[1] + .06 / k: p.role = h; continue
        if h in ('EYE', 'LASH', 'BROW') and abs(c[2] - eyes['L'][:, 2].mean()) * k < .05 and p.lo[0] < eyes['R'][:, 0].mean() and p.hi[0] > eyes['L'][:, 0].mean(): p.role = h; continue
        dm = (c - lip) * k
        if abs(dm[0]) < .036 and abs(dm[2]) < .035 and -.006 < dm[1] < .075 and z[0] < .085 and z[2] < .06:
            if h == 'TONGUE' or h != 'TEETH' and z[1] > 1.05 * z[0] and z[0] > .012 and abs(dm[0]) < .006: p.role = 'TONGUE'
            else:
                seam = lip[2]
                if p.size[2] * k > .016 and p.lo[2] < seam - .004 / k and p.hi[2] > seam + .006 / k: p.role = 'TEETH_UP'; p.split = seam
                else: p.role = 'TEETH?'
            continue
        if h in ('TEETH', 'TONGUE'): p.role = 'TEETH?' if h == 'TEETH' else h; continue
        v = p.V[:: max(1, len(p.V) // 150)]; near = np.median([st.find_nearest(x)[3] or 9 for x in v]) * k
        p.role = 'FOLLOW' if (h == 'FOLLOW' or near < .006 and p.c[2] < nose[2] and p.hi[1] < c[1] + .06 / k) and h != 'HEAD' else 'HEAD'
    te = [p for p in P if p.role == 'TEETH?']
    if te:
        zc = np.array([p.c[2] for p in te]); cut = (zc.min() + zc.max()) / 2 if np.ptp(zc) * k > .003 else lip[2]
        for p, q in zip(te, zc): p.role = 'TEETH_UP' if q > cut else 'TEETH_LOW'
    d['k'] = k; d['skin'] = P.index(skin); d['first'] = best[0]; log({r: sum(p.role == r for p in P) for r in ROLES if any(p.role == r for p in P)}); return d
