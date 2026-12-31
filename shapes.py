# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from mathutils.bvhtree import BVHTree
from .find import unit, tris, vnormals, face_points, Problem
from collections import defaultdict
from .face import *
from .job import tick, reached
from .face import _T


def bary(P, A, B, C):
    v0, v1, v2 = B - A, C - A, P - A; a, b, c, d, e = ((v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1), (v2 * v0).sum(-1), (v2 * v1).sum(-1)); q = np.maximum(a * c - b * b, 1e-30); y = (c * d - b * e) / q; z = (a * e - b * d) / q; return np.stack([1 - y - z, y, z], -1)


class Head:
    """everything known about one face, in the character's own space scaled to the template's size"""


def study(V, T, EV=None, ET=None, det=None, log=lambda *a: None):
    """V, T: skin triangles. EV, ET: eyes. All in one space, looking to -Y"""
    t = template(); h = Head(); d = det or face_points(V, T, EV, ET); f = d['face']; ok = t.face_ok & ~np.isnan(f[:, 0])
    if ok.sum() < 200: raise Problem("I can't read the face. It must look to the front (-Y) and nothing may cover it.")
    a, b = t.face[ok], f[ok]; s = np.linalg.norm(b - b.mean(0)) / np.linalg.norm(a - a.mean(0)); c = b.mean(0); h.k = 1 / s; h.c = c; h.o = a.mean(0); to = lambda X: (X - c) / s + h.o; h.to = to
    h.V = to(V); h.T = T; h.f = to(f); h.neck = to(np.array([[0, 0, d['neck']]]))[0, 2]; h.top = to(np.array([[0, 0, d['top']]]))[0, 2]; h.EV = to(EV) if EV is not None else None; h.ET = ET; H = 1.7
    from .find import Scene
    keep = (h.V[:, 2] > h.neck - .12)[T].all(1); h.keep = keep; h.S = Scene(h.V, T[keep], h.EV, ET); st = BVHTree.FromPolygons(h.V.tolist(), T[keep].tolist(), all_triangles=True); h.stree = st; h.E, h.cnt = edges(T); h.g = Graph(len(V), h.E)
    h.seam, h.mouth, h.hid = mouth_line(h.V, T[keep], h.E, h.cnt, st, h.f, H)
    if h.seam is None: x = h.f[MOUTH_IN]; h.seam = np.stack([np.interp(np.linspace(0, 1, 41), np.linspace(0, 1, 11), x[:, k]) for k in range(3)], 1); h.mouth = 'guess'
    w = np.ptp(h.seam[:, 0]); h.near = np.linalg.norm((h.V - h.seam.mean(0)) * [1, .6, 1], axis=1) < 1.6 * max(w, .035); h.lab = lip_label(h.V, h.E, h.seam, H, h.near, h.hid if h.mouth == 'bag' else None)
    mid = (abs(h.V[:, 0] - h.seam[:, 0].mean()) < .3 * w) & (h.V[:, 1] < h.seam[:, 1].min() + .012); e = h.E[mid[h.E].all(1) & h.near[h.E].all(1)]; h.glued = int((h.lab[e[:, 0]] * h.lab[e[:, 1]] < 0).sum())
    h.con = {q: eye_edge(h.S, h.f, q, H, True) if h.EV is not None else None for q in 'LR'}
    # pairs of places: character -> template
    P = []; Q = []; W = []
    skip = set(LIPS)
    for q in 'LR':
        if h.con[q] is not None: skip |= set(EYE_LM[q])
    for i in np.nonzero(ok)[0]:
        if i in skip: continue
        if any(h.con[q] is not None and (((h.f[i] - h.con[q].mean(0)) / (np.ptp(h.con[q], 0) + 1e-9))[[0, 2]] ** 2).sum() < .62 for q in 'LR'): continue
        if any((((t.face[i] - z.mean(0)) / (np.ptp(z, 0) + 1e-9))[[0, 2]] ** 2).sum() < .45 for z in (t.conL, t.conR)) and h.con['L'] is not None: continue
        if (((h.f[i] - h.seam.mean(0)) / [.62 * w, 1, .3 * w])[[0, 2]] ** 2).sum() < 1: continue
        P.append(h.f[i]); Q.append(t.face[i]); W.append(1.)
    for q, z in (('L', t.conL), ('R', t.conR)):
        if h.con[q] is not None: P += list(h.con[q][::2]); Q += list(z[::2]); W += [30.] * 24
    P += list(h.seam[::2]); Q += list(t.seam[::2]); W += [30.] * 21
    for hs, src, out in ((h.V[(h.V[:, 2] > h.neck)], None, P), (t.V[(t.V[:, 2] > t.neck_z) & ~t.free], None, Q)):
        out += [hs[np.argmax(hs[:, 2])], hs[np.argmax(hs[:, 1])]]
    W += [.3, .3]; P, Q, W = np.array(P), np.array(Q), np.array(W); h.pairs = (P, Q)
    reached(.08); f1 = TPS(P, Q, W, .003)
    # rest of the visible skin: laid onto the template, used as more pairs, two rounds
    out_ = np.nonzero(~h.hid & (h.V[:, 2] > h.neck - .02) & (np.bincount(T.ravel(), minlength=len(V)) > 0))[0]; rng = np.random.default_rng(1); vn = vnormals(h.V, T); tn = vnormals(t.V, t.T)
    for r in range(2):
        s_ = out_[rng.permutation(len(out_))[:500]]; x = f1(h.V[s_]); J = f1.jac(h.V[s_]); n = unit(np.einsum('nab,nb->na', np.linalg.inv(J).transpose(0, 2, 1), vn[s_])); A = []; B = []
        reached(.12 + .04 * r)
        for i, p, m in zip(s_, x, n):
            tick()
            tr, fc = t.tree[1, 0]; g = tr.find_nearest(p, .04)
            if g[0] is None or h.lab[i] != 0 and h.near[i] and np.linalg.norm(h.V[i] - h.seam.mean(0)) < .8 * w: continue
            if np.array(g[1]) @ m < .6: continue
            A.append(h.V[i]); B.append(np.array(g[0]))
        if len(A): f1 = TPS(np.r_[P, A], np.r_[Q, B], np.r_[W, np.full(len(A), .3 * (r + 1))], .003); h.f2 = TPS(np.r_[P, A], np.r_[Q, B], np.r_[W, np.full(len(A), .3)], .06)
    h.map = f1; log('seam', h.seam[0].round(3), h.seam[20].round(3), h.seam[-1].round(3), 'lm', h.f[[61, 13, 291]].round(3).tolist()); log('mouth', h.mouth, 'glued', h.glued, 'width %.3f' % w, 'eyes', {q: h.con[q] is not None for q in 'LR'}); return h


def carry(h):
    """motion of the template on every point of the character"""
    t = template(); V = h.V; act = np.nonzero(V[:, 2] > h.neck - .06)[0]; x = h.map(V[act]); D = np.zeros((len(t.keys), len(V), 3)); far = np.zeros(len(V)); ti = np.zeros((len(V), 3), int); tb = np.zeros((len(V), 3))
    for i, p in zip(act, x):
        lab = h.lab[i] or 1; tick()
        if h.lab[i] == 0: tr, f = t.tree[1, 0]; tr2, f2 = t.tree[-1, 0]; g = tr.find_nearest(p); g2 = tr2.find_nearest(p); g, f = (g, f) if g[3] <= g2[3] else (g2, f2)
        else: tr, f = t.tree[lab, 1 if h.hid[i] else 0]; g = tr.find_nearest(p)
        q = f[g[2]]; ti[i] = q; tb[i] = bary(np.array(g[0]), *t.V[q]); far[i] = g[3]
    J = np.linalg.inv(h.f2.jac(V[act])); J9 = np.tile(np.eye(3).ravel(), (len(V), 1)); J9[act] = J.reshape(-1, 9); J9 = h.g.smooth(J9, np.full(len(V), .5), 12)
    # mouth and chin turn and scale as one piece, so lips stay lips
    r = np.linalg.norm((V - h.seam.mean(0) + [0, 0, .01]) * [1, .7, 1], axis=1); g = np.clip(1.7 - r / .055, 0, 1); g = g * g * (3 - 2 * g); inn = r < .05; m9 = np.median(J9[inn], 0); J9 = J9 * (1 - g[:, None]) + m9 * g[:, None]; h.J = m9.reshape(3, 3)
    d = np.einsum('nc,kncq->knq', tb, t.K[:, ti]); fade = np.clip(1.6 - far / .02, 0, 1); d *= fade[None, :, None]; D = np.einsum('nab,knb->kna', J9.reshape(-1, 3, 3), d); D[:, V[:, 2] <= h.neck - .06] = 0
    h.far = far; h.tq = ti, tb; w = np.full(len(V), .35); D = h.g.smooth(D.transpose(1, 0, 2).reshape(len(V), -1), w, 3).reshape(len(V), len(t.keys), 3).transpose(1, 0, 2).copy(); return D


def pieces(n, T):
    """connected pieces: a number for every point"""
    p = np.arange(n)
    while True:
        q = p.copy(); m = q[T].min(1)
        for k in range(3): np.minimum.at(q, T[:, k], m)
        q = q[q]
        if (q == p).all(): break
        p = q
    return np.unique(p, return_inverse=True)[1]


def rim_loop(h, C, c, w):
    """the edge of the lids on the character's own edges: the cheapest way round the eye that keeps to the sharp ridge or to an open border"""
    import heapq
    V = h.V; m = C.mean(0); near = (np.linalg.norm((V - m) * [1, .7, 1], axis=1) < 1.0 * w) & (V[:, 1] < c[1] + .3 * w); T = h.T[near[h.T].all(1)]; e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); fi = np.tile(np.arange(len(T)), 3); N = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])); ctr = V[T].mean(1); k = np.sort(e, 1); u, inv = np.unique(k, axis=0, return_inverse=True); inv = inv.ravel(); o = np.argsort(inv); st = np.r_[0, np.cumsum(np.bincount(inv))]
    ridge = np.zeros(len(u)); front = np.zeros(len(u))
    for i in range(len(u)):
        tick(); f = fi[o[st[i]:st[i + 1]]]; front[i] = (-N[f, 1]).max()
        if len(f) == 1: ridge[i] = 1.6
        elif len(f) == 2:
            a = np.arccos(np.clip(N[f[0]] @ N[f[1]], -1, 1)); ridge[i] = a if (ctr[f[1]] - ctr[f[0]]) @ N[f[0]] < 0 else -a
    # a fan of small bends counts as one: take the bend of the neighbourhood as well
    vb = np.zeros(len(V)); np.maximum.at(vb, u[:, 0], ridge); np.maximum.at(vb, u[:, 1], ridge); q = V[:, [0, 2]] - m[[0, 2]]; D = np.min(np.linalg.norm(V[:, None, [0, 2]][near] - C[None][:, :, [0, 2]], axis=2), 1); dc = np.full(len(V), 9.); dc[near] = D; ins = np.zeros(len(V)); poly = C[:, [0, 2]]
    x, z = V[:, 0], V[:, 2]; inside = np.zeros(len(V), bool)
    for p0, p1 in zip(poly, np.roll(poly, -1, 0)): t = (p0[1] > z) != (p1[1] > z); inside ^= t & (x < (p1[0] - p0[0]) * (z - p0[1]) / ((p1[1] - p0[1]) or 1e-12) + p0[0])
    ln = np.linalg.norm(V[u[:, 0]] - V[u[:, 1]], axis=1); r = np.maximum(ridge, .6 * np.minimum(vb[u[:, 0]], vb[u[:, 1]])); hid = h.lidhid; dd = dc[u].mean(1) / w; cost = ln * (.08 + np.exp(-np.clip(r, 0, 2) / .3)) * (1 + 6 * np.where(inside[u].any(1), 1.5 * dd, dd)) * (1 + 1.5 * hid[u].mean(1)) * (1 + 3 * np.clip((.45 - front) / .45, 0, 1))
    nb = defaultdict(list)
    for (i, j), g in zip(u.tolist(), cost): 
        # crossing of the ray that goes from the middle straight up
        a, b_ = q[i], q[j]; cr = 0
        if (a[0] > 0) != (b_[0] > 0):
            y = a[1] + (b_[1] - a[1]) * (-a[0]) / (b_[0] - a[0])
            if y > 0: cr = 1 if a[0] <= 0 else -1
        nb[i].append((j, g, cr)); nb[j].append((i, g, -cr))
    starts = sorted({(i) for i in nb for j, g, cr in nb[i] if cr == 1}, key=lambda i: dc[i])[:14]; best = None
    for s0 in starts:
        dist = {(s0, 0): 0.}; prev = {}; Q = [(0., s0, 0)]
        while Q:
            d, i, l = heapq.heappop(Q); tick()
            if d > dist.get((i, l), 9e9): continue
            if (i, l) == (s0, 1) or best is not None and d >= best[0]: break
            for j, g, cr in nb[i]:
                m_ = l + cr
                if m_ not in (0, 1, -1): continue
                if d + g < dist.get((j, m_), 9e9): dist[j, m_] = d + g; prev[j, m_] = (i, l); heapq.heappush(Q, (d + g, j, m_))
        if (s0, 1) in prev and (best is None or dist[s0, 1] < best[0]):
            p = [(s0, 1)]
            while p[-1] != (s0, 0): p.append(prev[p[-1]])
            best = (dist[s0, 1], [i for i, _ in p[:-1]])
    return best[1] if best else None


class Lid:
    """one eye: the edge of the lids, the ball, and how every point beside it turns round the ball"""
    def __init__(s, h, side):
        s.side = side; C = h.con[side]; V = h.V; s.C = C; w = np.ptp(C[:, 0]); m = C.mean(0); E = h.EV; pc = h.epc; ids = [k for k in range(pc.max() + 1) if np.linalg.norm((((E[pc == k].min(0) + E[pc == k].max(0)) / 2) - m)[[0, 2]]) < 1.1 * w]; e = E[np.isin(pc, ids)] if ids else E[np.linalg.norm((E - m)[:, [0, 2]], axis=1) < .75 * w]
        lo, hi = e.min(0), e.max(0); r = (hi[0] - lo[0]) / 2; c = np.array([(lo[0] + hi[0]) / 2, lo[1] + r, (lo[2] + hi[2]) / 2]); loop = rim_loop(h, C, c, w); s.loop = loop
        q = V[loop] if loop is not None and len(loop) > 5 else C; m = (q.min(0) + q.max(0)) / 2; w = np.ptp(q[:, 0]); rr = np.linalg.norm(q - c, axis=1); s.flat = flat = bool((hi[1] - lo[1]) < 1.1 * r or not .8 < (hi[2] - lo[2]) / max(hi[0] - lo[0], 1e-9) < 1.25 or rr.min() < .93 * r or rr.max() > 1.5 * r)
        if flat: r = 1.05 * w; c = np.array([m[0], min(np.percentile(q[:, 1], 10), lo[1] + .3 * w) + r, m[2]])
        s.c, s.r = c, r; R = V[loop] if loop is not None and len(loop) > 5 else C; s.exact = R is not C; w = np.ptp(R[:, 0]); s.w = w; s.R = R; i0, i1 = np.argmin(R[:, 0]), np.argmax(R[:, 0]); ax = R[i1] - R[i0]; ax[1] = 0; ax = unit(ax); s.ax = ax; s.up = unit(np.array([-ax[2], 0, ax[0]])); s.fw = np.array([0, -1., 0]); s.B = np.stack([s.ax, s.up, s.fw])
        X = (R - c) @ s.B.T; a = np.arctan2(X[:, 1], X[:, 2]); xs = np.linspace(X[:, 0].min(), X[:, 0].max(), 41); s.xs = xs; n = len(R); j = np.arange(n); k0, k1 = sorted((i0, i1)); A = np.arange(k0, k1 + 1); B = np.r_[np.arange(k1, n), np.arange(0, k0 + 1)]
        if a[A].mean() < a[B].mean(): A, B = B, A
        def arc(k): o = np.argsort(X[k, 0], kind='stable'); return np.interp(xs, X[k, 0][o], a[k][o])
        s.U, s.L = arc(A), arc(B); s.U = np.maximum(s.U, s.L); M = s.L + .2 * (s.U - s.L); kn = np.array([.25, .5, .25])
        for _ in range(6): M[1:-1] = np.convolve(M, kn, 'valid')
        s.M = M; s.ra = a; up = np.zeros(n, bool); up[A] = True; s.rup = up; s.th = np.interp(X[:, 0], xs, M) - a      # turn of every rim point to the closing line
        s.op = float((s.U - s.L).max()); Y = (V - c) @ s.B.T; s.X = Y; va = np.arctan2(Y[:, 1], Y[:, 2]); s.a = va; s.rad = np.hypot(Y[:, 1], Y[:, 2])
        near = (np.linalg.norm(V - m, axis=1) < 2.4 * w) & (V[:, 1] < c[1] + .5 * r) & ((h.lab == 0) | (V[:, 2] > .45 * h.seam[20, 2] + .55 * m[2])); s.near = near; ii = np.nonzero(near)[0]; P2 = np.c_[X[:, 0], a * r]; S0, S1 = P2, np.roll(P2, -1, 0); q = np.c_[Y[ii, 0], va[ii] * r]; d = S1 - S0; t = np.clip(((q[:, None] - S0) * d).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1); dist = np.linalg.norm(q[:, None] - (S0 + t[..., None] * d), axis=2); k = dist.argmin(1); f = t[np.arange(len(ii)), k]; dm = dist[np.arange(len(ii)), k]; s.k = k; k2 = (k + 1) % n
        s.ii = ii; s.f = f; s.k2 = k2; s.dm = dm
        br = h.f[BROW_LM[side]]; br = br[~np.isnan(br[:, 0])]; ba = np.median(np.arctan2((br - c) @ s.up, (br - c) @ s.fw)); trav = s.op * r; s.span = (float(np.clip(.8 * (ba - s.U.max()) * r, .35 * trav, 1.2 * trav)), float(max(.55 * trav, .15 * w)))
        upv = np.where(up[k], 1., 0) * (1 - f) + np.where(up[k2], 1., 0) * f; sp = s.span[0] * upv + s.span[1] * (1 - upv)
        # inside the opening or behind it: moves like the rim, less deep in the socket
        behind = np.clip((s.rad[ii] / r - .55) / .35, 0, 1); ins = h.lidhid[ii] | (s.rad[ii] < np.interp(k, np.arange(n), np.hypot(X[:, 1], X[:, 2])) - .12 * r); o = np.clip(1 - dm / sp, 0, 1); g = o * o * (3 - 2 * o); g = np.where(ins, behind * np.clip(1 - dm / (1.2 * w), 0, 1), g); g[Y[ii, 2] < 0] = 0
        if not flat: q_ = np.hypot(X[:, 1], X[:, 2]); stick = (s.rad[ii] - q_[k] * (1 - f) - q_[k2] * f) / r; g = g * np.where(ins | (upv < .5), 1, np.clip(1.25 - stick / .28, 0, 1))      # the brow that stands out over the eye does not roll down with the lid
        s.gi = g; s.g = np.zeros(len(V)); s.g[ii] = g; s.insv = np.zeros(len(V), bool); s.insv[ii] = ins
        s.isrim = np.zeros(len(V), bool)
        if s.exact: s.isrim[loop] = True; s.g[loop] = 1
        s.h = h; near_ = np.nonzero(np.linalg.norm((E - s.R.mean(0))[:, [0, 2]], axis=1) < .75 * s.w)[0]; s.eyefront = [i for i in near_ if (lambda g: g[0] is None or g[0][1] > E[i, 1] - 2e-4)(h.etree.ray_cast([E[i, 0], E[i, 1] - .06, E[i, 2]], (0, 1, 0), .1))]

    def turn(s, up, lo):
        """moves the lids by a share of the way: 1 = to the closing line, below 0 = open further. Radius keeps clear of the eye. Gives the move and the bow of the way there"""
        h = s.h; rt = s.th * np.where(s.rup, up, lo); th = np.zeros(len(h.V)); th[s.ii] = (rt[s.k] * (1 - s.f) + rt[s.k2] * s.f) * s.g[s.ii]
        fix = s.isrim
        for _ in range(3): q = h.g.mean(th)[:, 0]; th = np.where(fix | ~s.near, th, .5 * th + .5 * q)
        if s.exact: th[s.loop] = rt
        if up == lo == 1:
            M = np.interp(s.X[:, 0], s.xs, s.M); past = ~s.isrim & (h.lidhid | s.insv) & s.near & (np.sign(s.a - M) != np.sign(s.a + th - M)) & (s.g > .3); th[past] = (M - s.a)[past]
        mv = np.nonzero(np.abs(th) > 1e-5)[0]; b = s.a[mv] + th[mv]; r0 = s.rad[mv]; r1 = r0.copy(); rh = r0.copy(); x = s.X[mv, 0]; T3 = 3 * s.r; x0, x1 = s.xs[0] - .1 * s.w, s.xs[-1] + .1 * s.w; s.lim = s.L.min() - .15, s.U.max() + .15
        def eye(xx, ang):
            tick(); d = np.array([0, np.sin(ang), np.cos(ang)]) @ s.B; o = s.c + xx * s.ax; g = h.etree.ray_cast(o + d * T3, -d, T3); return T3 - g[3] if g[0] is not None else 0.
        for j, i in enumerate(mv):
            if h.lidhid[i] and not s.isrim[i]: continue
            e0 = eye(x[j], s.a[i])
            if e0 and r0[j] < e0 - .004: continue        # wall of the socket behind the eye
            cl = np.clip(r0[j] - e0, .0007, .004) if e0 else .0007
            if not (x0 < x[j] < x1 and s.lim[0] < b[j] < s.lim[1]): continue
            r1[j] = max(r0[j], eye(x[j], b[j]) + cl); rh[j] = max((r0[j] + r1[j]) / 2, eye(x[j], s.a[i] + th[i] / 2) + cl)
        def pos(r, ang): return np.stack([x, r * np.sin(ang), r * np.cos(ang)], 1)
        D = np.zeros((len(h.V), 3)); W = np.zeros_like(D); r1 = s._even(mv, r1); rh = s._even(mv, rh); D[mv] = (pos(r1, b) - s.X[mv]) @ s.B; mid = (pos(rh, s.a[mv] + th[mv] / 2) - s.X[mv]) @ s.B; W[mv] = mid - .5 * D[mv]; return D, W

    def beside(s, P, up, lo):
        """the same turn for loose things at the lid: lashes, lines, make-up"""
        X = (P - s.c) @ s.B.T; a = np.arctan2(X[:, 1], X[:, 2]); r = np.hypot(X[:, 1], X[:, 2]); R = (s.R - s.c) @ s.B.T; S0 = np.c_[R[:, 0], s.ra * s.r]; S1 = np.roll(S0, -1, 0); q = np.c_[X[:, 0], a * s.r]; d = S1 - S0; t = np.clip(((q[:, None] - S0) * d).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1); dist = np.linalg.norm(q[:, None] - (S0 + t[..., None] * d), axis=2); k = dist.argmin(1); n = np.arange(len(P)); f = t[n, k]; k2 = (k + 1) % len(R); rt = s.th * np.where(s.rup, up, lo); u = s.rup[k]; o = np.clip(1.25 - dist[n, k] / np.where(u, s.span[0], s.span[1]), 0, 1); th = (rt[k] * (1 - f) + rt[k2] * f) * o; b = a + th
        def pos(b): return np.stack([X[:, 0], r * np.sin(b), r * np.cos(b)], 1)
        D = (pos(b) - X) @ s.B; return D, (pos(a + th / 2) - X) @ s.B - .5 * D

    def _even(s, mv, r):
        """lift beside a lifted point, so the lid stays smooth"""
        h = s.h; l = np.zeros(len(h.V)); l[mv] = r - s.rad[mv]; a = l.copy(); z = s.near & ~h.lidhid & ~s.insv
        for _ in range(4): a = np.where(z, np.maximum(l, .85 * h.g.mean(a)[:, 0]), a)
        return s.rad[mv] + a[mv]


BARY = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4.


def clear(h, l, f, d, gap=.0005):
    """also the middle of every lid face passes in front of the eye, not only its corners"""
    d = d.copy(); ln = np.linalg.norm(d, axis=1); amp = np.minimum(ln / max(ln.max() * .12, 1e-9), 1)
    for _ in range(5):
        X = h.V + d; c = np.zeros(len(X))
        for t in f:
            q = BARY @ X[t]; tick()
            for p in q:
                g = h.etree.ray_cast([p[0], p[1] - .08, p[2]], (0, 1, 0), .1)
                if g[0] is not None and 0 < p[1] - g[0][1] + gap < .012: c[t] = np.maximum(c[t], p[1] - g[0][1] + gap)
        tr = BVHTree.FromPolygons(X.tolist(), f.tolist(), all_triangles=True) if len(f) else None
        for p in (h.EV[l.eyefront] if tr else ()):
            tick(); g = tr.ray_cast([p[0], p[1] - .03, p[2]], (0, 1, 0), .042)
            if g[0] is not None and g[0][1] > p[1] - gap: t = f[g[2]]; c[t] = np.maximum(c[t], g[0][1] - p[1] + gap)
        if c.max() < 5e-5: break
        c = c * 1.1; a = c.copy()
        for _ in range(3): a = np.maximum(c, .8 * h.g.mean(a)[:, 0])
        d[:, 1] -= a * amp
    return d


def behind(h, d, deep, near, gap=.0008):
    """what lies inside (lid lining, socket, mouth bag) stays behind the moved outer skin"""
    d = d.copy(); out = h.T[h.keep]; X = h.V + d; m = near & (np.linalg.norm(d, axis=1) > 1e-5)
    if not m.any(): return d
    lo, hi = X[near].min(0) - .01, X[near].max(0) + .01; f = out[~deep[out].any(1)]; f = f[((X[f].min(1) < hi) & (X[f].max(1) > lo)).all(1)]; q = out[deep[out].any(1) & near[out].any(1)]
    if not len(f) or not len(q): return d
    use, g_ = np.unique(f, return_inverse=True); g_ = g_.reshape(-1, 3).tolist(); t = BVHTree.FromPolygons(X[use].tolist(), g_, all_triangles=True); t0 = BVHTree.FromPolygons(h.V[use].tolist(), g_, all_triangles=True)
    e_ = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 0]]]), 1), axis=0); v_ = np.unique(q); at = [np.stack([v_] * 3, 1), np.c_[e_, e_[:, 1]], q]; sp = np.cumsum([len(a) for a in at])[:2]; wt = [np.array([1., 0, 0]), np.array([.5, .5, 0]), np.full(3, 1 / 3)]; pts = lambda Z: np.concatenate([np.einsum('nkc,k->nc', Z[a], w) for a, w in zip(at, wt)])          # corners, middles of edges and faces, each once
    def need(t_, P):
        c = np.zeros(len(P))
        for i, p in enumerate(P):
            tick(); g = t_.ray_cast([p[0], p[1] - .05, p[2]], (0, 1, 0), .08)
            if g[0] is not None and -.02 < g[0][1] + gap - p[1] < .006: c[i] = max(g[0][1] + gap - p[1], 0)
        return c
    rest = need(t0, pts(h.V))
    for _ in range(4):
        c = np.where(rest > 0, 0, need(t, pts(h.V + d))); e = np.zeros(len(d))
        for a, c_ in zip(at, np.split(c, sp)):
            for k in range(3): np.maximum.at(e, a[:, k], c_)
        e[~deep] = 0
        if e.max() < 5e-5: break
        d[:, 1] += e
    return d


LIDS = (('eyeBlink', 1., 1.),)


def make(h, log=lambda *a: None):
    """the shapes: h.D, and for the lids the bow of their way: h.arc"""
    reached(.2); t = template(); D = carry(h); V = h.V; key = {k: i for i, k in enumerate(t.keys)}; h.key = key; h.lids = {}; h.arc = {}
    if h.EV is not None:
        h.etree = BVHTree.FromPolygons(h.EV.tolist(), h.ET.tolist(), all_triangles=True); h.epc = pieces(len(h.EV), h.ET); near = np.zeros(len(V), bool)
        for q in 'LR':
            if h.con[q] is not None: near |= np.linalg.norm(V - h.con[q].mean(0), axis=1) < 1.1 * np.ptp(h.con[q][:, 0])
        both = BVHTree.FromPolygons(h.S.V.tolist(), h.S.T.tolist(), all_triangles=True); h.lidhid = hidden(V, h.T, both, 1.7, near)
    for q, S in (('L', 'Left'), ('R', 'Right')):
        reached(.3 if q == 'L' else .45)
        if h.con[q] is None: continue
        l = h.lids[q] = Lid(h, q); log(q, 'ball r %.4f w %.4f open %.2f' % (l.r, l.w, l.op), 'rim', len(l.loop) if l.exact else None, 'flat', l.flat, 'span', np.round(l.span, 4))
        for nm, up, lo in LIDS:
            tick(); k = key[nm + S]; own, bow = l.turn(up, lo) if up or lo else (0, 0); D[k] = own + 0.
            if up > .2 or lo > .2:
                f = h.T[(np.linalg.norm(D[k], axis=1) > 2e-4)[h.T].any(1) & ~(h.lidhid | l.insv)[h.T].any(1) & l.near[h.T].all(1)]; a_ = D[k].copy(); D[k] = clear(h, l, f, D[k]); bow = bow + .5 * (a_ - D[k]); bow = clear(h, l, f, .5 * D[k] + bow) - .5 * D[k]
            if up or lo: h.arc[nm + S] = bow
        g = np.clip(1.2 * l.g, 0, 1); n_ = int(np.clip(.35 * l.w / max(np.median(np.linalg.norm(V[h.E[:, 0]] - V[h.E[:, 1]], axis=1)[l.near[h.E].all(1)]), 1e-4), 2, 20)) ** 2; g = np.maximum(g, np.clip(1.5 * h.g.smooth(g[:, None], np.full(len(V), .6), min(n_, 120))[:, 0], 0, 1))[:, None]
        for nm in key:
            if not nm.startswith('eye'): D[key[nm]] = D[key[nm]] * (1 - g)          # mouth, nose and frown leave the edge of the lids alone
    e_ = h.E[h.hid[h.E].sum(1) == 1]; h.lipedge = np.zeros(len(V), bool); h.lipedge[e_.ravel()] = True
    j = key['jawOpen']; w = np.ptp(h.seam[:, 0]); a = np.clip((np.abs(V[:, 0] - h.seam[20, 0]) / (w / 2) - .45) / .55, 0, 1); a = a * a * (3 - 2 * a); r = np.clip(1.5 - np.linalg.norm((V - h.seam[20]) * [.6, .5, 1], axis=1) / (.75 * w), 0, 1); keep = 1 - .8 * (1 - a) * r * (h.lab > 0); keep = h.g.smooth(keep[:, None], .5 * (h.lab > 0), 6)[:, 0]; D[j] *= keep[:, None]      # the upper lip stays, only its corners give way
    r = np.linalg.norm((V - h.seam[20]) * [1, .8, 1], axis=1); far_ = np.clip((V[:, 1] - h.f[152, 1] - .012 if not np.isnan(h.f[152, 1]) else r - .05) / .02, 0, 1); u = .6 * np.clip((r - .035) / .03, 0, 1) * np.maximum(far_, 0); n_ = max(12, int(.03 / max(np.median(np.linalg.norm(V[h.E[:, 0]] - V[h.E[:, 1]], axis=1)[(r[h.E] < .1).all(1)]), 1e-4) * 6))
    D[j] = h.g.smooth(D[j], u, min(n_, 80))      # no step along the jaw line
    reached(.6)
    for k, i in key.items():
        if k.startswith(('mouth', 'jaw')): D[i] = behind(h, D[i], h.hid & h.near & ~h.lipedge, h.near)
    h.D = D; return D


class Mouth:
    """teeth and tongue: the upper teeth stay, the lower ones go with the jaw bone, nothing comes through the skin"""
    def __init__(s, h):
        s.h = h; V = h.V; d = h.D[h.key['jawOpen']]; n = np.linalg.norm(d, axis=1); low = (h.lab < 0) & ~h.hid & (n > .8 * n[h.lab < 0].max()); s.chin = low if low.sum() > 8 else (h.lab < 0) & (n > .6 * n[h.lab < 0].max()); s.tri = h.T[h.keep & ~h.hid[h.T].any(1)]
        c = h.seam[20]; at = (np.abs(V[:, 0] - c[0]) < .062) & (np.abs(V[:, 2] - c[2]) < .075); s.tri = s.tri[at[s.tri].any(1)]; s.use, s.tri = np.unique(s.tri, return_inverse=True); s.tri = s.tri.reshape(-1, 3).tolist(); s.trees = {}          # only the skin in front of the mouth, one tree for each shape

    def jaw(s, k, P):
        """the turn and shift of the chin, for a stiff piece"""
        A = s.h.V[s.chin]; B = A + s.h.D[k][s.chin]; a, b = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - a).T @ (B - b)); S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); Q = Vt.T @ S @ U.T; ang = np.arccos(np.clip((np.trace(Q) - 1) / 2, -1, 1))
        if ang > np.radians(32): Q = np.eye(3)
        return (P - a) @ Q.T + b - P

    def poke(s, X, P, key):
        """how far each point must go back to lie behind the skin in front of it"""
        t = s.trees.get(key)
        if t is None: t = s.trees[key] = BVHTree.FromPolygons(X[s.use].tolist(), s.tri, all_triangles=True)
        r = np.zeros(len(P))
        for i, p in enumerate(P):
            tick(); g = t.ray_cast([p[0], p[1] - .06, p[2]], (0, 1, 0), .09)
            if g[0] is not None: r[i] = g[0][1] + .0012 - p[1]
        return r

    def move(s, P, role, T=None):
        h = s.h; E = edges(T)[0] if T is not None and len(T) else None; D = np.zeros((len(h.key), len(P), 3)); rest = np.maximum(s.poke(h.V, P, ''), 0); low = role in ('TEETH_LOW', 'TONGUE')
        for k, i in h.key.items():
            if low and k.startswith('jaw'): D[i] = s.jaw(i, P)
            if not k.startswith(('mouth', 'jaw')): continue
            bases = [(h.V + h.D[i], D[i])]
            for X, d in bases:
                nd = s.poke(X, P + d, k) - rest; nd = nd[(nd > 0) & (nd < .03)]
                if len(nd): D[i, :, 1] += min(float(nd.max()), .012)
                for _ in range(3):          # what still shows gives way by itself, with its neighbours
                    Y = P + D[i]; e = np.maximum(s.poke(X, Y, k) - rest, 0); e[e > .03] = 0
                    if E is not None and len(E): m = (Y[E[:, 0]] + Y[E[:, 1]]) / 2; q = np.maximum(s.poke(X, m, k) - np.maximum(rest[E[:, 0]], rest[E[:, 1]]), 0); q[q > .03] = 0; np.maximum.at(e, E[:, 0], q); np.maximum.at(e, E[:, 1], q)
                    if e.max() < 1e-4: break
                    D[i, :, 1] += np.minimum(e, .012)
        return D


def extra(h, P, T, kind):
    """motion for things beside the skin: brows, lashes, beard follow the skin or the lid, points on the eye follow the eye. Gives D and the bows"""
    arc = {k: np.zeros((len(P), 3)) for k in h.arc}; K = h.T[h.keep]; pc = pieces(len(P), T); f = np.zeros((len(P), 3), int); g = [None] * len(P)
    for k in range(pc.max() + 1):       # a moustache belongs to the upper lip as a whole, a chin beard to the lower
        i = np.nonzero(pc == k)[0]; use = K; n0 = [h.stree.find_nearest(P[j]) for j in i]
        if kind == 'FOLLOW':
            lab = h.lab[K[[q[2] for q in n0]]]; up, lo = (lab > 0).sum(), (lab < 0).sum(); mi = np.abs(P[i][:, 0] - P[i][:, 0].mean()) < .15 * np.ptp(P[i][:, 0]); top = np.median(P[i][mi if mi.any() else slice(None)][:, 2]) > h.seam[20, 2]
            if up + lo and up + lo > .2 * len(lab): use = K[~(h.lab[K] == (-1 if top else 1)).any(1) & ~h.hid[K].any(1)]; tr = BVHTree.FromPolygons(h.V.tolist(), use.tolist(), all_triangles=True); n0 = [tr.find_nearest(P[j]) for j in i]
        tick()
        for j, q in zip(i, n0): g[j] = q; f[j] = use[q[2]]
    b = bary(np.array([q[0] for q in g]), h.V[f[:, 0]], h.V[f[:, 1]], h.V[f[:, 2]]); D = np.einsum('nc,kncq->knq', b, h.D[:, f]); moved = {}
    if kind == 'FOLLOW': return D, {k: np.einsum('nc,ncq->nq', b, v[f]) for k, v in h.arc.items()}
    for q, l in h.lids.items():
        S = {'L': 'Left', 'R': 'Right'}[q]; m = l.R.mean(0); w = l.w
        for k in range(pc.max() + 1):
            i = np.nonzero(pc == k)[0]; c = (P[i].min(0) + P[i].max(0)) / 2
            if np.linalg.norm((c - m)[[0, 2]]) > 1. * w or abs(P[i][:, 0] - m[0]).max() > 1.2 * w: continue
            X = (P[i] - l.c) @ l.B.T; a = np.arctan2(X[:, 1], X[:, 2]); ins = (a < np.interp(X[:, 0], l.xs, l.U)) & (a > np.interp(X[:, 0], l.xs, l.L)) & (X[:, 0] > l.xs[0]) & (X[:, 0] < l.xs[-1])
            if ins.mean() > .85 and np.ptp(P[i][:, 0]) < .6 * w:       # a light spot on the eye
                D[:, i] = 0
                continue
            for nm, up, lo in LIDS:
                if up or lo:
                    j = h.key[nm + S]; v, bow = l.beside(P[i], up, lo); w1 = v.copy()
                    for full, X_ in ((True, h.V + h.D[j]), (False, h.V + .5 * h.D[j] + h.arc[nm + S])):       # stays in front of the skin that moved
                        tr = moved.get((j, full)) or moved.setdefault((j, full), BVHTree.FromPolygons(X_.tolist(), h.T[h.keep].tolist(), all_triangles=True)); y = P[i] + (v if full else .5 * v + bow); add = np.zeros(len(i))
                        for n_, p_ in enumerate(y):
                            tick()
                            g_ = tr.ray_cast([p_[0], p_[1] - .05, p_[2]], (0, 1, 0), .1)
                            if g_[0] is not None and p_[1] > g_[0][1] - .0005: add[n_] = min(p_[1] - g_[0][1] + .0005, .012)
                        if full: v = v.copy(); v[:, 1] -= add; bow = bow + .5 * (w1 - v)
                        else: bow = bow.copy(); bow[:, 1] -= add
                    D[j, i] = v; arc[nm + S][i] = bow
    return D, arc


def way_inside(h):
    """how far it is along the skin from the upper lip through the mouth to the lower lip, in the middle. Short = the lips are one skin"""
    import heapq
    V = h.V; w = np.ptp(h.seam[:, 0]); m = h.seam[20]; ok = (np.abs(V[:, 0] - m[0]) < .3 * w) & h.near; nb = defaultdict(list)
    for a, b in h.E[ok[h.E].all(1)].tolist(): l = np.linalg.norm(V[a] - V[b]); nb[a].append((b, l)); nb[b].append((a, l))
    f = np.nonzero(ok & ~h.hid & (V[:, 1] < m[1] + .01))[0]; dz = V[f, 2] - m[2]; up = f[(dz > .002) & (dz < .012)]; lo = set(f[(dz < -.002) & (dz > -.012)].tolist())
    if not len(up) or not lo: return 1.
    dist = {int(i): V[i, 2] - m[2] for i in up}; Q = [(d, i) for i, d in dist.items()]; heapq.heapify(Q)
    while Q:
        d, i = heapq.heappop(Q)
        if d > dist[i]: continue
        if i in lo: return d + m[2] - V[i, 2]
        for j, l in nb[i]:
            if d + l < dist.get(j, 9.): dist[j] = d + l; heapq.heappush(Q, (d + l, j))
    return 1.
