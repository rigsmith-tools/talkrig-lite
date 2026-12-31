# SPDX-License-Identifier: GPL-3.0-or-later
"""TalkRig Lite: blink, jaw open and smile on a finished character that keeps its own mesh."""
import time
import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, PointerProperty, StringProperty
from . import job, offer
from .find import Problem

FIVE = ('eyeBlinkLeft', 'eyeBlinkRight', 'jawOpen', 'mouthSmileLeft', 'mouthSmileRight')
PLAY = ((0., .5, FIVE[:2]), (.7, 1.1, FIVE[:2]), (1.4, 2.6, FIVE[2:3]), (2.8, 4.4, FIVE[3:]))          # from, to in seconds, which shapes
_icon = None
_play = False
_read = None          # the character as last read, while the question before the start is open


class TRL_Line(bpy.types.PropertyGroup):
    text: StringProperty()
    icon: StringProperty(default='NONE')


class TRL_Obj(bpy.types.PropertyGroup):
    ob: PointerProperty(type=bpy.types.Object)


class TRL_Scene(bpy.types.PropertyGroup):
    skin: PointerProperty(type=bpy.types.Object)
    obs: CollectionProperty(type=TRL_Obj)
    lines: CollectionProperty(type=TRL_Line)
    warn: StringProperty()
    seen: StringProperty()          # what the Lite did on this model, for the pop-up


def say(s, L):
    s.lines.clear()
    for t, i in L: q = s.lines.add(); q.text = t; q.icon = i


def picked(ctx): return ctx.mode == 'OBJECT' and any(o.type in ('MESH', 'ARMATURE', 'EMPTY') for o in ctx.selected_objects)


def ours(s):
    """the skin, when its five shapes are there"""
    o = s.skin; return o if o is not None and o.name in bpy.context.view_layer.objects and o.data.shape_keys and 'talkrig' in o.data.shape_keys and any(n in o.data.shape_keys.key_blocks for n in FIVE) else None


class TRL_OT_ask(bpy.types.Operator):
    """Says what stands in the way, before anything is changed"""
    bl_idname = 'talkrig_lite.ask'; bl_label = 'Before I start: nothing is changed yet'; bl_options = {'INTERNAL'}

    def invoke(self, ctx, e): return ctx.window_manager.invoke_props_dialog(self, width=460, title=self.bl_label, confirm_text='Make Anyway')

    def draw(self, ctx):
        l = self.layout.column(align=True); s = ctx.scene.talkrig_lite
        for x in s.lines: l.label(text=x.text, icon='ERROR')
        if 'EYES_MELTED' in s.warn or 'LIPS_CLOSED' in s.warn: l.label(text='The full version can cut them free. The Lite makes what works on this mesh.', icon='INFO')

    def execute(self, ctx): bpy.ops.talkrig_lite.make('INVOKE_DEFAULT', sure=True); return {'CANCELLED'}


class TRL_OT_make(job.Long, bpy.types.Operator):
    bl_idname = 'talkrig_lite.make'; bl_label = 'Make 5 Face Shapes'; bl_options = {'REGISTER', 'UNDO'}; bl_description = 'Select your character first. Finds eyes, mouth and teeth and makes blink, jaw open and smile. Points, UVs, materials and weights stay as they are. Esc stops it and leaves the character as it was'
    sure: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    poll = classmethod(lambda cls, ctx: picked(ctx) and not _play and job.state is None)
    words = 'Making 5 face shapes'; Problem = Problem

    def invoke(self, ctx, e): self.seen = True; return self.begin(ctx)

    def execute(self, ctx):
        try: return self.at_once(ctx)
        except Problem as x: self.report({'WARNING'}, str(x)); return {'CANCELLED'}

    def steps(self, ctx):
        """nothing on the character changes before the last sums are done, so a stop leaves it as it was"""
        global _read
        from . import build
        t = time.time(); show = getattr(self, 'seen', False); obs = [o for o in build.family(ctx.selected_objects) if len(o.data.polygons)]; at = 0.
        if not obs: raise Problem('Select the mesh or the rig of your character.')
        was = build.same(obs); left = lambda: build.same(obs, was) if ctx.mode == 'OBJECT' else None; gone = 'The character was changed while I worked. Nothing was made. Press again.'
        if _read is None or _read[0] != was or not self.sure:
            M = build.grab(obs); P, d = yield (lambda: build.sort(M)), 0., .4
            d['auto'] = [p.role for p in P]; w = yield (lambda: build.warnings(P, d)), .4, .5
            at = .5; _read = was, P, d, w; s = ctx.scene.talkrig_lite
            if w and show and not self.sure: s.warn = ','.join(x[0] for x in w); say(s, [(x[1], 'ERROR') for x in w]); bpy.app.timers.register(ask, first_interval=.05); return {'CANCELLED'}
        _, P, d, w = _read; h, out, r = yield (lambda: build.think(P, d)), at, .95
        obs = left(); s = ctx.scene.talkrig_lite; _read = None
        if obs is None: raise Problem(gone)
        skin = obs[P[d['skin']].obj]; w = [x[0] for x in w]
        if len(build.notes(skin)) > 9: raise Problem('This character has the shapes of the full version already.')
        skip = [n for q, n in zip('LR', FIVE) if q not in h.lids] + (['jawOpen'] if 'LIPS_CLOSED' in w else [])          # what can't work on this mesh is not made
        n, kept = build.write(obs, P, d, h, out, skip); s.skin = skin; s.warn = ','.join(w); s.obs.clear()
        for o in obs: s.obs.add().ob = o
        bad = 'jawOpen' in skip; L = [('%d shapes on %s in %.0f s' % (5 - len(skip), skin.name, time.time() - t), 'CHECKMARK')]
        if kept: L.append(('%d shape%s you changed left alone' % (kept, 's' if kept > 1 else ''), 'LOCKED'))
        if r: q = max(v[-1][0] for v in r.values()); L.append(('Lids closed: %.1f%% of the eye still seen' % q, 'CHECKMARK' if q < 1 else 'ERROR'))
        else: L.append(('No open eyes found, so no blink was made', 'ERROR'))
        if bad: L.append(('The lips are grown together, so no jaw open was made', 'ERROR'))
        say(s, L); s.seen = '%s %s' % (skin.name, 'smiles now' if bad and not h.lids else 'smiles and opens the mouth now' if not h.lids else 'blinks and smiles now' if bad else 'blinks, opens the mouth and smiles now') + ', on your own mesh'; ctx.view_layer.objects.active = skin
        if show: bpy.app.timers.register(play, first_interval=.05)          # after this press is over
        return {'FINISHED'}


def later(op):
    """opens the next step in the window he works in"""
    for w in bpy.context.window_manager.windows:
        a = next((a for a in w.screen.areas if a.type == 'VIEW_3D'), None)
        if a is None: continue
        with bpy.context.temp_override(window=w, screen=w.screen, area=a, region=next(r for r in a.regions if r.type == 'WINDOW')):
            if op.poll(): op('INVOKE_DEFAULT')
        return


def ask(): later(bpy.ops.talkrig_lite.ask)


def play(): later(bpy.ops.talkrig_lite.play)


class TRL_OT_play(bpy.types.Operator):
    bl_idname = 'talkrig_lite.play'; bl_label = 'Show Them on My Character'; bl_description = 'The face blinks, opens the mouth and smiles once, 4 seconds. Esc stops it. No keyframes are set'
    poll = classmethod(lambda cls, ctx: ctx.mode == 'OBJECT' and ours(ctx.scene.talkrig_lite) is not None and not _play)

    def invoke(self, ctx, e):
        global _play
        self.o = ours(ctx.scene.talkrig_lite); kb = self.o.data.shape_keys.key_blocks; self.old = {n: kb[n].value for n in FIVE if n in kb}; self.at = 0.; self.t = time.time(); self.timer = ctx.window_manager.event_timer_add(1 / 30, window=ctx.window); ctx.window_manager.modal_handler_add(self); _play = True; return {'RUNNING_MODAL'}

    def pose(self, t):
        for n in self.old:
            v = 0.
            for a, b, w in PLAY:
                if n in w and a < t < b: v = min(1., 1.6 * np.sin(np.pi * (t - a) / (b - a)))
            self.o.data.shape_keys.key_blocks[n].value = v

    def stop(self, ctx):
        global _play
        _play = False; ctx.window_manager.event_timer_remove(self.timer)
        try:
            for n, v in self.old.items(): self.o.data.shape_keys.key_blocks[n].value = v
        except (ReferenceError, KeyError, AttributeError): return False
        return True

    def modal(self, ctx, e):
        if e.type == 'ESC': self.stop(ctx); return {'CANCELLED'}
        if e.type != 'TIMER': return {'PASS_THROUGH'}
        now = time.time(); self.at += min(now - self.t, .15); self.t = now; t = self.at          # a slow screen plays slower, no move is left out
        try: self.pose(t)
        except (ReferenceError, KeyError, AttributeError): self.stop(ctx); return {'CANCELLED'}
        if t < PLAY[-1][1] + .3: return {'RUNNING_MODAL'}
        if self.stop(ctx): bpy.ops.talkrig_lite.full('INVOKE_DEFAULT')          # here the Lite stops
        return {'FINISHED'}


class TRL_OT_rest(bpy.types.Operator):
    bl_idname = 'talkrig_lite.rest'; bl_label = 'Face at Rest'; bl_description = 'All sliders to 0'; bl_options = {'REGISTER', 'UNDO'}
    poll = TRL_OT_play.poll

    def execute(self, ctx):
        kb = ours(ctx.scene.talkrig_lite).data.shape_keys.key_blocks
        for n in FIVE:
            if n in kb: kb[n].value = 0
        return {'FINISHED'}


class TRL_OT_remove(bpy.types.Operator):
    bl_idname = 'talkrig_lite.remove'; bl_label = 'Remove the Shapes'; bl_description = 'Takes off everything TalkRig Lite made. The mesh is as before'; bl_options = {'REGISTER', 'UNDO'}
    poll = TRL_OT_play.poll

    def execute(self, ctx):
        from . import build
        s = ctx.scene.talkrig_lite; build.strip([x.ob for x in s.obs if x.ob is not None]); s.seen = ''; say(s, [('The shapes are off', 'CHECKMARK')]); return {'FINISHED'}


class TRL_PT_main(bpy.types.Panel):
    bl_label = 'TalkRig Lite'; bl_idname = 'TRL_PT_main'; bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'; bl_category = 'TalkRig Lite'

    def draw_header(self, ctx):
        i = _icon and _icon.get('talkrig')
        if i: self.layout.label(text='', icon_value=i.icon_id)

    def draw(self, ctx):
        l = self.layout; s = ctx.scene.talkrig_lite; o = ours(s); a = ctx.object
        if ctx.mode != 'OBJECT': l.label(text='Works in Object Mode', icon='INFO'); return
        if o is None: l.label(text='%s is selected' % a.name if picked(ctx) and a else 'Select your character first', icon='CHECKMARK' if picked(ctx) and a else 'INFO')
        r = l.row(); r.scale_y = 1.6
        if job.state is not None: r.progress(factor=job.state[0], text=job.state[1])
        else: r.operator('talkrig_lite.make', icon='SHAPEKEY_DATA', text='Make 5 Face Shapes' if o is None else 'Make Again')
        b = l.column(align=True)
        for x in s.lines:
            w = max(24, int(ctx.region.width / (7.2 * ctx.preferences.system.ui_scale)) - 4); t = x.text; first = True
            while t: k = len(t) if len(t) <= w else t.rfind(' ', 0, w) if t.rfind(' ', 0, w) > 0 else w; b.label(text=t[:k], icon=x.icon if first else 'BLANK1'); t = t[k:].strip(); first = False
        if any(x in s.warn for x in ('EYES_MELTED', 'LIPS_CLOSED')): offer.button(l, offer.CUT)
        if o is not None:
            kb = o.data.shape_keys.key_blocks; q = l.column(align=True)
            for n, t in zip(FIVE, ('Blink Left', 'Blink Right', 'Jaw Open', 'Smile Left', 'Smile Right')):
                if n in kb: q.prop(kb[n], 'value', text=t, slider=True)
            l.operator('talkrig_lite.play', icon='PLAY'); r = l.row(align=True); r.operator('talkrig_lite.rest', icon='LOOP_BACK'); r.operator('talkrig_lite.remove', text='Remove', icon='TRASH')
        offer.draw(l)


CLASSES = (TRL_Line, TRL_Obj, TRL_Scene, offer.TRL_OT_full, TRL_OT_ask, TRL_OT_make, TRL_OT_play, TRL_OT_rest, TRL_OT_remove, TRL_PT_main)


def register():
    global _icon
    import os
    from bpy.utils import previews
    _icon = previews.new(); f = os.path.join(os.path.dirname(__file__), 'data', 'icon.png')
    if os.path.isfile(f): _icon.load('talkrig', f, 'IMAGE')
    for c in CLASSES: bpy.utils.register_class(c)
    bpy.types.Scene.talkrig_lite = PointerProperty(type=TRL_Scene)


def unregister():
    global _icon, _read
    from bpy.utils import previews
    job.halt(); _read = None
    if _icon is not None: previews.remove(_icon); _icon = None
    del bpy.types.Scene.talkrig_lite
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)
