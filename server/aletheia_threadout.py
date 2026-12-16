"""
aletheia_threadout: output areas that also work from worker threads (Session 43b)

Since Session 43 the long jobs run in a worker thread so the page keeps answering clicks. ipywidgets output
areas ("with out: display(...)") only capture what the main thread shows: from a worker thread the picture went
nowhere, so a solved image stayed black. This patch makes "with out:", display(...) and out.clear_output()
work the same from any thread. It is applied once, on import.
"""
import threading

import ipywidgets as W

_tl = threading.local()
_main = threading.main_thread()


def _in_worker():
    return threading.current_thread() is not _main


_enter, _exit, _clear = W.Output.__enter__, W.Output.__exit__, W.Output.clear_output


def _o_enter(self):
    if _in_worker():
        stack = getattr(_tl, "stack", None) or []
        stack.append(self)
        _tl.stack = stack
        return self
    return _enter(self)


def _o_exit(self, *exc):
    if _in_worker():
        stack = getattr(_tl, "stack", None) or []
        if stack and stack[-1] is self:
            stack.pop()
        return False
    return _exit(self, *exc)


def _o_clear(self, *a, **k):
    if _in_worker():
        self.outputs = ()
        return None
    return _clear(self, *a, **k)


W.Output.__enter__, W.Output.__exit__, W.Output.clear_output = _o_enter, _o_exit, _o_clear

import IPython.display as _ipd                       # noqa: E402
try:
    import IPython.core.display_functions as _dfn    # noqa: E402
except Exception:                                    # older IPython
    _dfn = None
_display = _ipd.display


def display(*objs, **kw):
    stack = getattr(_tl, "stack", None) if _in_worker() else None
    if not stack:
        return _display(*objs, **kw)
    out = stack[-1]
    for o in objs:
        if isinstance(o, str):
            out.append_stdout(o + "\n")
        else:
            out.append_display_data(o)
    return None


_ipd.display = display
if _dfn is not None:
    _dfn.display = display
