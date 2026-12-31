# SPDX-License-Identifier: GPL-3.0-or-later
"""From Blender objects to numbers and back: reads a character, writes its shape keys. Points, order, UVs, materials and weights are never touched."""
import json
import re
import time
import zlib
import bpy
import numpy as np
from collections import defaultdict
from . import parts, shapes, face
from .face import EYE_LM
from .job import tick, reached
from .parts import R, ROLES, Problem

def read(obs):
    """every mesh at rest in world space: points, triangles, their materials, names"""
    out = []
    for o in obs:
        m = o.data; M = np.array(o.matrix_world); V = np.empty(len(m.vertices) * 3, 'f4'); (m.shape_keys.reference_key.data if m.shape_keys else m.vertices).foreach_get('co', V); V = V.reshape(-1, 3).astype('f8') @ M[:3, :3].T + M[:3, 3]; n = len(m.loop_triangles) or (m.calc_loop_triangles() or len(m.loop_triangles)); T = np.empty(n * 3, 'i4'); m.loop_triangles.foreach_get('vertices', T); k = np.empty(n, 'i4'); m.loop_triangles.foreach_get('material_index', k); out.append((V, T.reshape(-1, 3).astype(int), k, o.name, [q.name if q else '' for q in m.materials] or ['']))
    return out


ARC = '_arc'


def compute(P, d, log=lambda *a: None):
    """motion for every point of every piece that takes part. Gives h, {piece number: (D, bows)} in the character's own units"""
    skin = P[d['skin']]; ey = [p for p in P if p.role == 'EYE']; EV, ET = parts.join(ey) if ey else (None, None); d = dict(d); d2 = d
    if ey:
        try:
            q = face.face_points(skin.V, skin.T, EV, ET)
            if np.isnan(q['face'][:, 0]).sum() < 200: d2 = dict(d, **{k: q[k] for k in ('face', 'score', 'spread')})
        except Exception: pass
    h = shapes.study(skin.V, skin.T, EV, ET, det=d2, log=log); shapes.make(h, log=log); out = {d['skin']: (h.D, h.arc)}; mouth = None
    for i, p in enumerate(P):
        reached(.7 + .25 * i / len(P))
        if p.role in ('BROW', 'LASH', 'FOLLOW'): out[i] = shapes.extra(h, h.to(p.V), p.T, p.role)
        elif p.role in ('TEETH_UP', 'TEETH_LOW', 'TONGUE'):
            mouth = mouth or shapes.Mouth(h); X = h.to(p.V)
            if p.split is not None:
                lo = p.V[:, 2] < p.split; D = np.zeros((len(h.key), len(X), 3)); D[:, ~lo] = mouth.move(X[~lo], 'TEETH_UP'); D[:, lo] = mouth.move(X[lo], 'TEETH_LOW'); out[i] = (D, {})
            else: out[i] = (mouth.move(X, p.role, p.T), {})
    return h, out


def think(P, d):
    """all sums of one press, with the check of the lids. Changes nothing"""
    h, out = compute(P, d); reached(.95); return h, out, lids_report(h) if h.lids else {}




class Rest:
    """armatures stand in rest pose while we read"""
    def __init__(s, obs): s.a = {m.object for o in obs for m in o.modifiers if m.type == 'ARMATURE' and m.object} | {o.find_armature() for o in obs if o.find_armature()}
    def __enter__(s):
        s.old = {a: a.data.pose_position for a in s.a}
        for a in s.a: a.data.pose_position = 'REST'
        bpy.context.view_layer.update()
    def __exit__(s, *_):
        for a, p in s.old.items(): a.data.pose_position = p
        bpy.context.view_layer.update()


def family(sel):
    """all meshes that belong to what the user picked: same rig, same parent"""
    out = [o for o in sel if o.type == 'MESH']; rigs = {o for o in sel if o.type == 'ARMATURE'} | {a for o in out for a in [o.find_armature()] if a}
    for o in bpy.context.view_layer.objects:
        if o.type != 'MESH' or o in out or not o.visible_get(): continue
        p = o
        while p.parent: p = p.parent
        if o.find_armature() in rigs and rigs or any(o in s.children_recursive or p is s or (s.parent and p is s.parent and p.type != 'MESH') for s in sel): out.append(o)
    return out


def spin(M, a):
    q = np.round(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), 12); return [(V @ q.T, *r) for V, *r in M], q


def grab(obs):
    with Rest(obs): return read(obs)


def sort(M, log=lambda *a: None):
    """sorts what was read. Tries the four directions a character can face. Knows nothing of Blender, so it can run beside it"""
    err = best = None
    for n, a in enumerate((0, np.pi, np.pi / 2, -np.pi / 2)):
        reached(n * .2)
        N, q = spin(M, a); P = parts.cut_up(N)
        try: d = parts.sort_out(P, log)
        except Problem as e: err = err or e; continue
        d['spin'] = q; s = d['first'] * (1 + any(p.role == 'EYE' for p in P))
        if best is None or s > best[0]: best = (s, P, d)
        if s > 7: break          # a real front view, no need to turn
    if best is None: raise err
    return best[1:]


def eye_closed(face, side):
    """a sleeping face: the outline is a slit"""
    C = face[EYE_LM[side]]; C = C[~np.isnan(C[:, 0])]; return (C[2:7, 2].mean() - C[10:15, 2].mean()) / np.ptp(C[:, 0]) < .2


def warnings(P, d, h=None):
    """what stands in the way, said before anything is changed"""
    w = []
    s = P[d['skin']]; F = shapes.study(s.V, s.T, det=d) if h is None else h
    if not any(p.role == 'EYE' for p in P):
        F_ = F.f
        w.append(('EYES_SHUT', "The eyes are closed or part of the skin. They can't blink like this.") if any(eye_closed(F_, q) for q in 'LR') else ('EYES_MELTED', "The eyes are melted into the skin. They can't blink like this."))
    F.inside = shapes.way_inside(F)
    if F.mouth != 'cut' and F.inside < .03: w.append(('LIPS_CLOSED', "The lips are grown together. The mouth can't open like this."))
    if d['score'] < 6: w.append(('UNSURE', "I am not sure I read this face right. Check the result."))
    return w


def same(obs, was=None):
    """without was: how these meshes are now. With it: are they all still there and still like that"""
    if was is None: return [(o.name, digest(points(o)), len(o.data.polygons), digest(np.array(o.matrix_world))) for o in obs]
    now = [bpy.context.view_layer.objects.get(w[0]) for w in was]; return now if None not in now and same(now) == was else None


def points(o): v = np.empty(len(o.data.vertices) * 3, 'f4'); o.data.vertices.foreach_get('co', v); return v


def digest(a): return zlib.crc32(np.round(np.asarray(a, 'f4') * 2e5).astype('i4').tobytes())


def coords(kb):
    v = np.empty(len(kb.data) * 3, 'f4'); kb.data.foreach_get('co', v); return v.reshape(-1, 3)


def notes(o): return json.loads(o.data.shape_keys.get('talkrig', '{}')) if o.data.shape_keys else {}


def note(o, d): o.data.shape_keys['talkrig'] = json.dumps(d)


def drive(key, name, src, expr=None):
    """key[name] listens to the same shape on the skin"""
    path = 'key_blocks["%s"].value' % name; key.driver_remove(path); fc = key.driver_add(path); dr = fc.driver
    v = dr.variables.new(); v.name = 'v'; v.type = 'SINGLE_PROP'; t = v.targets[0]; t.id_type = 'KEY'; t.id = src[0]; t.data_path = 'key_blocks["%s"].value' % src[1]
    if expr: dr.type = 'SCRIPTED'; dr.expression = expr
    else: dr.type = 'SUM'


def write(obs, P, d, h, out, skip=()):
    """shape keys on every object that takes part. A shape the user changed by hand stays as it is"""
    skin_o = obs[P[d['skin']].obj]; keep = 0; names = list(h.key); q = d['spin']; made = 0; full = {}
    for k, o in sorted(enumerate(obs), key=lambda x: x[1] is not skin_o):          # the skin first: the others listen to its shapes
        L = [i for i in out if P[i].obj == k]
        if not L: continue
        n = P[L[0]].weld.max() + 1; D = np.zeros((len(names), n, 3)); A = defaultdict(lambda: np.zeros((n, 3)))
        for i in sorted(L, key=lambda i: P[i].role == 'SKIN'):
            D[:, P[i].idx] = out[i][0]
            for a, v in out[i][1].items(): A[a][P[i].idx] = v
        inv = P[L[0]].weld; L3 = np.linalg.inv(np.array(o.matrix_world)[:3, :3]) @ q.T / h.k; todo = {a: D[j] for a, j in h.key.items() if a not in skip}
        for a, v in A.items(): todo[a + ARC] = v
        me = o.data; full[o] = todo
        if o is not skin_o: todo = {a: v for a, v in todo.items() if np.abs(v).max() > 2e-6}
        if not todo: continue
        if not me.shape_keys: o.shape_key_add(name='Basis', from_mix=False)
        kb = me.shape_keys.key_blocks; base = coords(me.shape_keys.reference_key); info = notes(o)
        for a, v in todo.items():
            x = (v[inv] @ L3.T).astype('f4'); b = kb.get(a)
            if b is not None and a not in info: b.name = a + '.before'; b = None          # a shape the character brought itself
            if b is not None and digest(coords(b) - base) != info[a]['h']: keep += 1; continue
            if b is None: b = o.shape_key_add(name=a, from_mix=False); b.value = 0; b.slider_max = 1
            b.data.foreach_set('co', (base + x).ravel()); info[a] = dict(h=digest(coords(b) - base), s=1.); made += o is skin_o
        note(o, info); sk = skin_o.data.shape_keys
        for a in todo:
            if a.endswith(ARC): drive(me.shape_keys, a, (sk, a[:-len(ARC)]), 'max(0,4*v*(1-v))'); kb[a].mute = False          # helpers: the bow of the lids on their way
            elif o is not skin_o: drive(me.shape_keys, a, (sk, a))
        me.update()
    return made, keep


def strip(obs):
    """takes off every shape TalkRig made. What the character had before gets its name back"""
    for o in obs:
        info = notes(o)
        if not info: continue
        for a in info:
            b = o.data.shape_keys.key_blocks.get(a)
            if b: o.data.shape_keys.driver_remove('key_blocks["%s"].value' % a); o.shape_key_remove(b)
        kb = o.data.shape_keys.key_blocks if o.data.shape_keys else []
        for b in kb:
            if b.name.endswith('.before'): b.name = b.name[:-7]
        if len(kb) == 1: o.shape_key_remove(kb[0])
        elif o.data.shape_keys and 'talkrig' in o.data.shape_keys: del o.data.shape_keys['talkrig']


def lids_report(h):
    """share of the eye opening where the eye is seen, and how far it comes through a lid, at 25, 50, 75 and 100 %"""
    from mathutils.bvhtree import BVHTree
    r = {}
    for q, S in (('L', 'Left'), ('R', 'Right')):
        if q not in h.lids: continue
        l = h.lids[q]; d = h.D[h.key['eyeBlink' + S]]; bow = h.arc['eyeBlink' + S]; f = h.T[h.keep]; row = []; xs = np.linspace(l.R[:, 0].min(), l.R[:, 0].max(), 40); zs = np.linspace(l.R[:, 2].min() - .1 * l.w, l.R[:, 2].max() + .1 * l.w, 40)
        for v in (0, .25, .5, .75, 1):
            X = h.V + v * d + 4 * v * (1 - v) * bow; t = BVHTree.FromPolygons(X.tolist(), f.tolist(), all_triangles=True); seen = thru = 0; Y = (X[l.loop] - l.c) @ l.B.T if l.exact else None; a = np.arctan2(Y[:, 1], Y[:, 2]) if l.exact else None
            for x in xs:
                tick()
                if l.exact: up, lo = (np.interp(x - l.c[0], *(lambda o: (Y[o, 0], a[o]))(np.nonzero(m)[0][np.argsort(Y[m, 0])])) for m in (l.rup, ~l.rup))
                for z in zs:
                    e = h.etree.ray_cast([x, l.c[1] - .3, z], (0, 1, 0), .6)
                    if e[0] is None: continue
                    s = t.ray_cast([x, l.c[1] - .3, z], (0, 1, 0), .6)
                    if s[0] is None or s[0][1] > e[0][1]:
                        g = np.arctan2(z - l.c[2], l.c[1] - e[0][1]); seen += 1
                        if l.exact and not lo - .06 < g < up + .06 and s[0] is not None and s[0][1] - e[0][1] < .004: thru += 1
            row.append((seen, thru))
        n = max(row[0][0], 1); r[S] = [(100. * s / n, 100. * t_ / n) for s, t_ in row]
    return r
