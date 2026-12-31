# SPDX-License-Identifier: GPL-3.0-or-later
"""The buttons of the full version. A click opens a pop-up with a link to its page, nothing else."""
import textwrap
import bpy
from .edition import FULL_URL, PRICE

# name, icon, what it does, the three lines for the pop-up
NEXT = {
    'more': ('Makes all 52 face shapes and 15 mouth shapes for speech', 'SHAPEKEY_DATA'),
    'speak': ('Makes your character speak from a sound file', 'SOUND'),
    'rig': ('Puts handles on the face and a slider for each shape', 'OUTLINER_OB_ARMATURE'),
    'take': ('Plays an iPhone recording (Live Link Face .csv) on this face', 'IMPORT'),
    'body': ('Puts the face on your body rig: Rigify, Mixamo and others', 'ARMATURE_DATA'),
    'cut': ('Cuts grown-together lips open and frees melted eyes', 'MODIFIER'),
    'export': ('Writes glTF or FBX with rig, shapes and face animation', 'EXPORT'),
    'edit': ('Sculpt, mirror, strengthen or reset any single shape', 'SCULPTMODE_HLT')}
BUTTONS = (('All 52 Shapes', 'SHAPEKEY_DATA', ('more', 'speak', 'rig')), ('Speak from a Sound File', 'SOUND', ('speak', 'more', 'rig')), ('Face Controls', 'OUTLINER_OB_ARMATURE', ('rig', 'speak', 'take')), ('iPhone Face Capture', 'IMPORT', ('take', 'speak', 'rig')), ('Edit Shapes', 'SCULPTMODE_HLT', ('edit', 'more', 'speak')), ('Body Rig and Export', 'EXPORT', ('body', 'export', 'speak')))
CUT = ('Cut Free', 'MODIFIER', ('cut', 'speak', 'more'))


class TRL_OT_full(bpy.types.Operator):
    """Only in the full version. A click shows what it does and where to get it"""
    bl_idname = 'talkrig_lite.full'; bl_label = 'Get the Full Version'; bl_options = {'INTERNAL'}
    what: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, ctx, p):
        b = next((b for b in (*BUTTONS, CUT) if b[0] == p.what), None); return NEXT[b[2][0]][0] + '. Only in the full version of TalkRig' if b else cls.__doc__

    def invoke(self, ctx, e): return ctx.window_manager.invoke_props_dialog(self, width=430, title='This is where TalkRig Lite stops', confirm_text='Get the full version')

    def draw(self, ctx):
        l = self.layout; b = next((b for b in (*BUTTONS, CUT) if b[0] == self.what), None); s = ctx.scene.talkrig_lite; first = True; q = l.box().column()
        if b: q.label(text='%s is in the full version' % b[0], icon='LOCKED')
        for t in ([s.seen] if s.seen else [] if b else ['The Lite makes 5 shapes on your own character']):
            for x in textwrap.wrap(t, 62): q.label(text=x, icon='CHECKMARK' if first else 'BLANK1'); first = False
        q = l.box().column(); q.label(text='TalkRig, the full version:')
        for k in b[2] if b else CUT[2] if 'EYES_MELTED' in s.warn or 'LIPS_CLOSED' in s.warn else ('speak', 'more', 'rig'): q.label(text=NEXT[k][0], icon=NEXT[k][1])
        r = l.box().row(); r.alignment = 'CENTER'; r.scale_y = 1.3; r.label(text='%s, one payment' % PRICE)

    def execute(self, ctx): bpy.ops.wm.url_open(url=FULL_URL); return {'FINISHED'}


def button(l, b): l.operator('talkrig_lite.full', text=b[0], icon='LOCKED').what = b[0]


def draw(l):
    q = l.box(); q.label(text='In the full version:'); q = q.column(align=True)
    for b in BUTTONS: button(q, b)
    l.operator('talkrig_lite.full', icon='URL')
