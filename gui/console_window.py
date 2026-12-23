# SPDX-License-Identifier: GPL-2.0-only
# GURT - Copyright (C) the GURT authors.
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU General Public License version 2 as published by the
# Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; see the
# file LICENSE for details.
"""GURT-view: gui/console_window.py - File > Command prompt…: a console inside GURT, styled like the Windows Command Prompt.

Typing happens right after the prompt, in the same text area as the output, like a real terminal. The logic
(what the commands do) lives in console_core.py. Type "python" for a Python prompt and "exit()" to come back;
"exit" in command mode closes the window.
"""
import os
import queue
import sys
import threading
import tkinter as tk

import numpy as np

import console_core as cc

BG, FG = "#0C0C0C", "#CCCCCC"                 # the Windows console default colors


class ConsoleWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("GURT Command Prompt")
        self.geometry("860x500")
        self.configure(bg=BG)
        self._q = queue.Queue()
        self._busy = False
        self._python = False
        self._hist, self._hpos, self._draft = [], 0, ""
        self._ns = {"np": np, "app": app, "__name__": "__console__"}
        font = ("Consolas" if sys.platform.startswith("win") else "Courier", 11)

        t = tk.Text(self, bg=BG, fg=FG, insertbackground=FG, insertwidth=2, font=font, wrap="char",
                    relief="flat", bd=0, padx=6, pady=4, undo=False, cursor="xterm",
                    selectbackground=FG, selectforeground=BG, exportselection=False)
        sb = tk.Scrollbar(self, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(fill="both", expand=True)
        self._t = t
        t.mark_set("input_start", "1.0")
        t.mark_gravity("input_start", "left")
        t.bind("<Key>", self._on_key)
        t.bind("<Return>", self._submit)
        t.bind("<KP_Enter>", self._submit)
        t.bind("<Up>", lambda e: self._history(-1))
        t.bind("<Down>", lambda e: self._history(+1))
        t.bind("<Home>", self._home)
        t.bind("<Tab>", lambda e: "break")
        t.bind("<<Cut>>", lambda e: "break")
        t.bind("<<Paste>>", self._paste)
        t.bind("<Button-1>", lambda e: t.after_idle(t.focus_force))
        t.bind("<Enter>", lambda e: t.focus_set())        # keyboard follows the mouse into the console
        t.bind("<Control-l>", lambda e: (self._cls(), "break")[1])
        self.bind("<FocusIn>", lambda e: t.focus_set())

        self._emit("GURT Command Prompt\n"
                   "(c) the GURT authors. Type help for commands, python for a Python prompt.\n\n")
        self._prompt()
        t.focus_set()
        self._poll()

    def _emit(self, s):
        s = s.replace("\r\n", "\n")
        if "\r" in s:                                    # a progress counter: rewrite the current line
            first, *rest = s.split("\r")
            self._t.insert("end-1c", first)
            for part in rest:
                if self._t.compare("end-1c linestart", ">", "input_start"):    # never wipe the prompt line
                    self._t.delete("end-1c linestart", "end-1c")
                self._t.insert("end-1c", part)
        else:
            self._t.insert("end-1c", s)
        self._t.see("end")

    def _prompt_text(self):
        if self._python:
            return ">>> "
        p = os.getcwd()
        return (p if len(p) <= 3 else p.rstrip("/\\")) + ">"        # C:\> at a drive root, C:\Users\me> elsewhere

    def _prompt(self):
        self._emit(self._prompt_text())
        self._t.mark_set("input_start", "end-1c")
        self._t.mark_set("insert", "end-1c")
        self._t.see("end")

    def _cls(self):
        self._t.delete("1.0", "end")
        self._prompt()

    def _before_input(self):
        return self._t.compare("insert", "<", "input_start")

    def _on_key(self, e):
        ctrl = bool(e.state & 0x4)
        if ctrl and e.keysym.lower() == "c" and not self._t.tag_ranges("sel"):
            return self._interrupt()                       # Ctrl+C with nothing selected stops the running command
        if self._busy:
            return "break" if e.keysym not in ("Control_L", "Control_R") else None
        if e.keysym in ("BackSpace", "Left") and self._t.compare("insert", "<=", "input_start"):
            return "break"
        if ctrl and e.keysym.lower() in ("c", "a"):
            return None                                     # copy / select-all keep working
        if e.char or e.keysym in ("BackSpace", "Delete"):
            if self._before_input():                        # typing with the cursor in old output: jump to the prompt
                self._t.mark_set("insert", "end-1c")
            if self._t.tag_ranges("sel") and self._t.compare("sel.first", "<", "input_start"):
                self._t.tag_remove("sel", "1.0", "end")
        return None

    def _interrupt(self):
        if self._busy:
            try:
                import gurt_progress
                gurt_progress.request_cancel()
            except ImportError:
                pass
            self._emit("^C\n")
        else:
            self._emit("^C\n")
            self._prompt()
        return "break"

    def _home(self, e):
        if not self._busy:
            self._t.mark_set("insert", "input_start")
        return "break"

    def _paste(self, e):
        if self._busy:
            return "break"
        if self._before_input():
            self._t.mark_set("insert", "end-1c")
        return None

    def _set_input(self, text):
        self._t.delete("input_start", "end-1c")
        self._t.insert("input_start", text)
        self._t.mark_set("insert", "end-1c")

    def _history(self, d):
        if self._busy or not self._hist:
            return "break"
        if self._hpos == len(self._hist):
            self._draft = self._t.get("input_start", "end-1c")
        self._hpos = max(0, min(len(self._hist), self._hpos + d))
        self._set_input(self._draft if self._hpos == len(self._hist) else self._hist[self._hpos])
        return "break"

    def _submit(self, e=None):
        if self._busy:
            return "break"
        line = self._t.get("input_start", "end-1c").strip()
        self._emit("\n")
        if not line:
            self._prompt()
            return "break"
        self._hist.append(line)
        self._hpos, self._draft = len(self._hist), ""
        low = line.lower()
        if self._python:
            if low in ("exit()", "exit", "quit()", "quit"):
                self._python = False
                self._prompt()
                return "break"
            vol = getattr(self.app, "volume", None)
            self._ns["volume"] = vol
            try:
                self._ns["sweep"] = vol.sweeps[self.app.sweep_index.get()] if vol is not None else None
            except Exception:
                self._ns["sweep"] = None
            cc.run_python_line(line, self._ns, self._emit)           # on the GUI thread so it can touch the app
            self._prompt()
            return "break"
        if low in ("cls", "clear"):
            self._cls()
            return "break"
        if low == "exit":
            self.destroy()
            return "break"
        if low in ("python", "py"):
            self._python = True
            self._emit("Python prompt. app, volume, sweep and np are defined. exit() returns to the command prompt.\n")
            self._prompt()
            return "break"
        self._busy = True
        self._thread = threading.Thread(target=self._worker, args=(line,), daemon=True)
        self._thread.start()
        return "break"

    def _worker(self, line):
        rc = 1
        try:
            rc = cc.run_cli_line(line, lambda s: self._q.put(("out", s)))
        except BaseException as e:                      # whatever happens, the prompt must come back
            self._q.put(("out", f"{type(e).__name__}: {e}\n"))
        finally:
            self._q.put(("done", rc))

    def _poll(self):
        try:
            while True:
                kind, val = self._q.get_nowait()
                if kind == "out":
                    self._emit(val)
                else:
                    self._busy = False
                    if not self._t.get("end-2c", "end-1c") == "\n":
                        self._emit("\n")
                    self._emit("\n")
                    self._prompt()
        except queue.Empty:
            pass
        th = getattr(self, "_thread", None)
        if self._busy and th is not None and not th.is_alive() and self._q.empty():
            self._busy = False                           # worker died without reporting: unlock the prompt
            self._emit("\n")
            self._prompt()
        try:
            self.after(100, self._poll)
        except tk.TclError:
            pass
