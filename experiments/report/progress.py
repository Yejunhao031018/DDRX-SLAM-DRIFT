#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验进度上报：让 docs/dashboard.html 能实时显示"我在跑什么"。

用法一（在脚本里）：
    from experiments.report.progress import Reporter
    rep = Reporter("A3 重跑", total=len(frames))
    for i, fr in enumerate(frames):
        ...
        rep.update(i + 1, note=f"tk={tk:.0f} v={sp:.1f}")

用法二（命令行，给 shell 用）：
    python3 experiments/report/progress.py start --task "A3 重跑" --total 78
    python3 experiments/report/progress.py update --done 12 --note "tk=800"
    python3 experiments/report/progress.py log "翻到第 3 段"
    python3 experiments/report/progress.py done
    python3 experiments/report/progress.py idle

写两个文件：
  docs/status.js                  <- 被 dashboard.html 以 <script> 引入，可绕过 file:// 的 fetch 限制
  experiments/report/status.json  <- 给人/其它脚本读
"""
import json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(ROOT, "docs")
HERE = os.path.join(ROOT, "experiments", "report")
JSON_P = os.path.join(HERE, "status.json")
JS_P = os.path.join(DOCS, "status.js")
MAXLOG = 12


def _read():
    try:
        with open(JSON_P, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"state": "idle", "task": "", "done": 0, "total": 0,
                "logs": [], "note": "", "started": None, "updated": None}


def _write(d):
    d["updated"] = time.time()
    os.makedirs(DOCS, exist_ok=True)
    os.makedirs(HERE, exist_ok=True)
    with open(JSON_P, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    with open(JS_P, "w", encoding="utf-8") as f:
        f.write("window.STATUS = " + json.dumps(d, ensure_ascii=False) + ";\n")


def set_state(state=None, task=None, total=None, done=None, note=None,
              log=None, clear_logs=False):
    d = _read()
    if state is not None:
        d["state"] = state
        if state == "running" and not d.get("started"):
            d["started"] = time.time()
    if task is not None:
        d["task"] = task
    if total is not None:
        d["total"] = int(total)
    if done is not None:
        d["done"] = int(done)
    if note is not None:
        d["note"] = str(note)
    if clear_logs:
        d["logs"] = []
    if log is not None:
        logs = d.get("logs") or []
        logs.append({"t": time.strftime("%H:%M:%S"), "msg": str(log)})
        d["logs"] = logs[-MAXLOG:]
    _write(d)
    return d


class Reporter:
    """脚本内的进度上报器。全部异常都吞掉——绝不能让日志把实验搞挂。"""

    def __init__(self, task, total=0, log_every=1.0):
        self.total = total
        self._last = 0.0
        self._every = log_every
        try:
            set_state(state="running", task=task, total=total, done=0,
                      note="", clear_logs=True)
            set_state(started=time.time())
        except Exception:
            pass

    def update(self, done, note="", force=False):
        now = time.time()
        if not force and now - self._last < self._every:
            return
        self._last = now
        try:
            set_state(done=done, note=note)
        except Exception:
            pass

    def log(self, msg):
        try:
            set_state(log=msg)
        except Exception:
            pass

    def done(self, note="完成"):
        try:
            set_state(state="done", done=self.total or None, note=note)
        except Exception:
            pass

    def fail(self, msg):
        try:
            set_state(state="failed", note=msg, log=msg)
        except Exception:
            pass


def _cli(argv):
    if not argv:
        print(json.dumps(_read(), ensure_ascii=False, indent=1))
        return
    cmd, rest = argv[0], argv[1:]
    kw = {}
    pos = []
    i = 0
    while i < len(rest):
        if rest[i].startswith("--"):
            k = rest[i][2:]
            v = rest[i + 1] if i + 1 < len(rest) else ""
            kw[k] = v
            i += 2
        else:
            pos.append(rest[i])
            i += 1
    if cmd == "start":
        print(json.dumps(set_state(state="running", task=kw.get("task", ""),
                                   total=int(kw["total"]) if "total" in kw else 0,
                                   done=0, note="", clear_logs=True),
                         ensure_ascii=False))
    elif cmd == "update":
        print(json.dumps(set_state(done=int(kw["done"]) if "done" in kw else None,
                                   note=kw.get("note")), ensure_ascii=False))
    elif cmd == "log":
        print(json.dumps(set_state(log=" ".join(pos)), ensure_ascii=False))
    elif cmd == "done":
        print(json.dumps(set_state(state="done", note=kw.get("note", "完成")),
                         ensure_ascii=False))
    elif cmd == "fail":
        print(json.dumps(set_state(state="failed", note=" ".join(pos)), ensure_ascii=False))
    elif cmd == "idle":
        print(json.dumps(set_state(state="idle", task="", note="", clear_logs=True),
                         ensure_ascii=False))
    else:
        print(__doc__)


if __name__ == "__main__":
    _cli(sys.argv[1:])
