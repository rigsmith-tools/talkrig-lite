# SPDX-License-Identifier: GPL-3.0-or-later
"""Long work that Esc can stop. The sums run on a second thread, but never at the same time as Blender: it works only while Blender waits for it, a tenth of a second at a time, and it never touches Blender's data."""
import threading
import time
import bpy

_job = None
state = None          # (share done, words) while a button is at work, for the panel


class Stop(BaseException):
    """not an Exception, so no "except Exception" on the way holds it up"""


def reached(x):
    """how much of the sums is behind us, 0 to 1"""
    if _job is not None: _job.p = max(_job.p, x)
    tick()


def creep():
    """one more piece of work whose number is not known before"""
    if _job is not None: _job.p += .05 * (1 - _job.p)
    tick()


def tick():
    """called all over the sums: hands back to Blender when the time is up"""
    j = _job
    if j is not None and (j.stop or time.perf_counter() > j.until) and threading.get_ident() == j.id: j.rest()


class Job:
    def __init__(s, f): s.f = f; s.go, s.back = threading.Semaphore(0), threading.Semaphore(0); s.stop = s.done = False; s.out = s.err = s.id = None; s.until = s.p = 0.; s.t = threading.Thread(target=s.run, name='TalkRig', daemon=True); s.t.start()

    def run(s):
        s.id = threading.get_ident(); s.go.acquire()
        try:
            if not s.stop: s.out = s.f()
        except Stop: pass
        except BaseException as e: s.err = e
        s.done = True; s.f = None; s.back.release()

    def rest(s):
        s.back.release(); s.go.acquire()
        if s.stop: raise Stop

    def step(s, secs=.1):
        """lets the sums run for a moment. True when they are done"""
        global _job
        if not s.done:
            _job = s; s.until = time.perf_counter() + secs; s.go.release()
            try: s.back.acquire()
            finally: _job = None
        if s.done: s.t.join()
        return s.done

    def cancel(s):
        s.stop = True
        while not s.done: s.step(0)
        s.out = None


class Long:
    """a button whose steps(ctx) is a generator: what changes Blender stands in it, the sums are given out as (function, share from, share to) and come back as the result"""
    words = 'Working'
    # Problem: the class of errors with words for the user. told(ctx, text): where they are shown

    def at_once(self, ctx):
        """without a window, or from a script"""
        g = self.steps(ctx); r = None
        while True:
            try: f, _, _ = g.send(r)
            except StopIteration as e: return e.value or {'FINISHED'}
            r = f()

    def begin(self, ctx):
        global state
        self.g = self.steps(ctx); self.job = None; self.span = 0., 0.; r = self.on(ctx, None)
        if r != {'RUNNING_MODAL'}: return r
        state = 0., self.words; self.shown = self.wait = self.left = 0.; self.timer = ctx.window_manager.event_timer_add(.01, window=ctx.window); ctx.window_manager.modal_handler_add(self); ctx.window.cursor_modal_set('WAIT'); self.show(ctx); _open.append(self); return r

    def on(self, ctx, r, err=None):
        """goes on with the steps, up to the next sums"""
        try: f, a, b = self.g.throw(err) if err is not None else self.g.send(r)
        except StopIteration as e: return e.value or {'FINISHED'}
        except self.Problem as e: self.report({'WARNING'}, str(e)); return {'CANCELLED'}
        self.job = Job(f); self.span = a, b; return {'RUNNING_MODAL'}

    def show(self, ctx):
        global state
        now = time.perf_counter()
        if now - self.shown < self.wait: return
        a, b = self.span; x = a + (b - a) * (self.job.p if self.job else 0); w = '%s: %d %%. Esc stops it' % (self.words, 100 * x)
        if state is not None and state[1] == w: return
        state = x, w; self.shown = now; ctx.workspace.status_text_set(w)
        for win in ctx.window_manager.windows:
            for ar in win.screen.areas:
                if ar.type == 'VIEW_3D': [rg.tag_redraw() for rg in ar.regions if rg.type == 'UI']

    def end(self, ctx):
        global state
        if self not in _open: return
        state = None; _open.remove(self); ctx.window_manager.event_timer_remove(self.timer)
        for ws in bpy.data.workspaces: ws.status_text_set(None)
        for win in ctx.window_manager.windows:
            win.cursor_modal_restore()
            for ar in win.screen.areas: ar.tag_redraw()

    def drop(self):
        if self.job is not None: self.job.cancel(); self.job = None
        self.g.close()

    def modal(self, ctx, e):
        if self.job is None: self.end(ctx); return {'CANCELLED'}          # the add-on was switched off meanwhile
        if e.type == 'ESC' and e.value == 'PRESS': self.drop(); self.end(ctx); self.report({'INFO'}, 'Stopped. Nothing was changed'); return {'CANCELLED'}
        if e.type != 'TIMER': return {'RUNNING_MODAL'}          # nobody changes the character while it is worked on
        self.wait = max(self.wait * .98, .25, 10 * (time.perf_counter() - self.left)) if self.left else .25          # a slow screen gets fewer pictures, so it costs no time
        if not self.job.step(min(.5, max(.1, time.perf_counter() - self.left)) if self.left else .1): self.show(ctx); self.left = time.perf_counter(); return {'RUNNING_MODAL'}
        j, self.job = self.job, None
        try: r = self.on(ctx, j.out, j.err)
        except BaseException: self.end(ctx); raise
        if r != {'RUNNING_MODAL'}: self.end(ctx)
        return r

    def cancel(self, ctx):
        """Blender itself ends it: another file, or quit"""
        if getattr(self, 'job', None) is not None: self.drop(); self.end(ctx)


_open = []


def halt():
    """the add-on is switched off"""
    for o in list(_open): o.drop(); o.end(bpy.context)
