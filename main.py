"""
one-file MVP: агент в песочнице (Ollama, JSON-tools).
Архитектура: Agent (своя петля, свой контекст) + user_handle() + main-оркестратор.
    agent.py            — system prompt, schema, stream_chat, trim
    tools.py            — resolve_path, RUNNERS (message/write/read/list/execute)
    config.py / ui.py   — inline ниже (для MVP в одном файле)
"""

import json
import os
import shutil
import subprocess
import sys
import time
import re

import argparse
from dataclasses import dataclass, field
from typing import Callable

import requests

# ────────────────────────────── config ──────────────────────────────

class Cfg:
    def __init__(self):
        self.endpoint           = "http://localhost:11434"
        self.model              = "lfm3:1.7b"
        self.home               = "sandbox"
        self.role               = "You are a fast and accurate coding assistant"
        self.user_tag           = ">"
        self.temperature        = 0.1
        self.num_ctx            = 4096
        self.ctx_budget         = 0.6
        self.keep_alive         = -1    # keep model in VRAM
        self.stream             = True
        self.thinking           = False
        self.plan_mode          = True
        self.timeout            = 10    # запуск программы
        self.build_timeout      = 30    # компиляция (медленнее запуска)
        self.max_runs           = 8
        self.max_errors         = 2
        self.debug = {
            "config":           True,
            "system_prompt":    False,
            "schema":           False,
            "response_raw":     True,
            "thinking":         True,
            "done":             True,
        }
        self.startup = {
            "clear_console":    False,
            "clear_sandbox":    True,
        }
        self.chat_lang          = "russian"
        self.code_stack         = "c++"
        self.exit_codes         = ("exit", "quit", "bye", "q")

cfg = Cfg()

# ────────────────────────────── ui ──────────────────────────────────

class UI:
    RST    = "\033[0m"
    GRAY   = "\033[90m"         # raw, telemetry
    GREEN  = "\033[38;5;114m"   # user
    SAND   = "\033[38;5;180m"   # harness
    ORANGE = "\033[38;5;214m"   # model
    YELLOW = "\033[38;5;226m"   # warnings
    RED    = "\033[38;5;196m"   # errors
    BLUE   = "\033[38;5;33m"    # test
    BLUE2  = "\033[38;5;122m"   # bash

    def say(self, text: str, color: str = "") -> None:
        print(f"{color}{text}{self.RST}" if color else text)

    def user(self, text: str) -> None:
        print(f"{self.GREEN}{cfg.user_tag} {text}{self.RST}")

    def raw(self, text: str)  -> None: self.say(text, self.GRAY)
    def err(self, text: str)  -> None: self.say(text, self.RED)
    def sys(self, text: str)  -> None: self.say(text, self.SAND)
    def exe(self, text: str)  -> None: self.say(text, self.BLUE2)
    def warn(self, text: str) -> None: self.say(text, self.YELLOW)
    def test(self, text: str) -> None: self.say(text, self.BLUE)

    def stat(self, stats: dict, context_len: int = 0,
             extra: list | None = None) -> None:
        if not stats.get("eval_count"):
            return
        gen_s = stats["eval_duration"] / 1e9
        pr_s  = stats.get("prompt_eval_duration", 0) / 1e9
        load  = stats.get("load_duration", 0) / 1e9
        parts = [f"gen: {stats['eval_count'] / gen_s:.1f} tok/s"]
        if pr_s:
            parts.append(f"prompt: {stats['prompt_eval_count'] / pr_s:.1f} tok/s")
        if load:
            parts.append(f"load: {load:.1f}s")

        used = stats.get("prompt_eval_count", 0)
        if used:
            pct = used / cfg.num_ctx * 100
            flag = " !" if pct >= 90 else ""      # близко к переполнению
            parts.append(f"ctx: {used}/{cfg.num_ctx} ({pct:.0f}%){flag}")

        if stats.get("body_bytes"):
            parts.append(f"{stats['body_bytes'] / 1024:.1f} KB")
        if context_len:
            parts.append(f"msgs: {context_len}")
        if extra:                                  # t_gen / t_tool и прочее
            parts.extend(extra)
        self.raw(" | ".join(parts))

ui = UI()

# ────────────────────────────── tools ───────────────────────────────

BUILD_RECIPES = {
    "debug":   ["g++", "-std=c++17", "-O0", "-g"],
    "release": ["g++", "-std=c++17", "-O2"],
}
RUN_RECIPES = {
    ".cpp": ["{exe}"],
    ".py":  ["python", "{src}"],
}
PICK_ENTRY_KNOWN_EXT = {".cpp", ".py"}
LIST_HIDDEN_ARTIFACTS = {".exe", ".o", ".obj", ".out"}

def resolve_path(target: str) -> str:
    """Относительные пути внутри cfg.home. Выход из песочницы — ошибка.
    ВАЖНО (решение №5): абсолютный путь /etc/x после strip('/') становится
    etc/x — тихо кладётся ВНУТРЬ песочницы. Зафиксировано тестом
    test_absolute_path_behavior; менять поведение — только осознанно."""
    target = (target or "").replace("\\", "/").strip("/")
    parts = [p for p in target.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError("target must be a file path")
    if ".." in parts:
        raise ValueError(f"path '{target}' escapes sandbox. "
                         "Files live inside 'sandbox/' only.")
    if parts[0] == cfg.home:
        parts = parts[1:]
    return os.path.join(cfg.home, *parts)

def sandboxed(fn: Callable) -> Callable:
    """Перехватывает ошибки ранеров и возвращает их в отчёт-формате модели.
    TypeError/AttributeError — баги кода: пробрасываем, не маскируем."""
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as e:             # resolve_path: выход из песочницы
            return f"error: {e}"
        except (TypeError, AttributeError) as e:
            raise                           # баг кода — не прятать
        except Exception as e:              # open, os.remove, subprocess — страховка
            return f"error: runner failure: {type(e).__name__}: {e}"
    return wrapper

def run_message(target: str, content: str = "") -> str:
    return ""

# experimental
LAST_WRITTEN: str | None = None # module state: последний target run_write

@sandboxed
def run_write(target: str, content: str = "") -> str:
    global LAST_WRITTEN
    path = resolve_path(target)
    os.makedirs(os.path.dirname(path) or cfg.home, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    ext = os.path.splitext(path)[1].lower()
    hint = ("\nCall 'execute' to build and run the project."
            if ext in PICK_ENTRY_KNOWN_EXT else "")
    LAST_WRITTEN = os.path.relpath(path, cfg.home).replace("\\", "/")
    return (f"saved: {path} ({os.path.getsize(path)} B)" + hint)

@sandboxed
def run_read(target: str, content: str = "") -> str:
    path = resolve_path(target)
    if not os.path.isfile(path):
        return (f"error: file not found: {path}. "
                "Call 'list' to see what files exist in the sandbox.")
    with open(path, encoding="utf-8") as f:
        return f"file: {path}\n{f.read()}"

@sandboxed
def run_list(target: str, content: str = "") -> str:
    entries = []
    for root, dirs, files in os.walk(cfg.home):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for name in files:
            if os.path.splitext(name)[1].lower() in LIST_HIDDEN_ARTIFACTS:
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, cfg.home).replace("\\", "/")
            entries.append(f"{rel} ({os.path.getsize(full)} B)")
    if not entries:
        return "sandbox is empty."
    return "sandbox files:\n" + "\n".join(sorted(entries))


PLAN_FILE_RE = re.compile(r"\b\w[\w\-]*\.(cpp|py|md|txt|h|hpp)\b", re.I)
PLAN_TOOLS = {"write", "read", "execute", "list", "delete", "message"}

def _plan_validate(steps) -> str | None:
    if not isinstance(steps, list):
        return "plan: 'steps' must be a JSON array of strings"
    if not 1 <= len(steps) <= 4:
        return f"plan: {len(steps)} steps — allowed 1..4"
    for i, s in enumerate(steps, 1):
        if not isinstance(s, str) or not s.strip():
            return f"plan: step {i} is empty"
        words = s.strip().lower().split()
        tool = words[0].strip(",")
        if tool not in PLAN_TOOLS:
            return (f"plan: step {i} must start with a tool name "
                    f"({', '.join(sorted(PLAN_TOOLS))}); got '{s.strip()}'")
        # сигнатура: у execute нет произвольных аргументов — только режим
        if tool == "execute":
            if len(words) > 1 and words[1].strip(",") not in ("debug", "release"):
                return (f"plan: step {i} — 'execute' takes 'debug' or 'release', "
                        f"got '{s.strip()}'; rewrite it")
        if tool in ("write", "delete", "read") and not PLAN_FILE_RE.search(s):
            return f"plan: step {i} must name a file to {tool}"
    return None

@sandboxed
def run_plan(target: str, content: str = "") -> str:
    try:
        steps = json.loads(content) if content else None
    except (ValueError, TypeError):
        steps = None
    err = _plan_validate(steps)
    if err:
        return f"error: {err}"
    return f"plan accepted ({len(steps)} steps)"

# run_execute helper
def _pick_entry() -> tuple[str | None, str]:
    cands = []
    for root, _, files in os.walk(cfg.home):
        for f in files:
            if os.path.splitext(f)[1].lower() in PICK_ENTRY_KNOWN_EXT:
                cands.append(os.path.join(root, f))
    if not cands:
        return None, ("error: no source file (.cpp/.py) in the sandbox — "
                      "write a file first")
    if len(cands) > 1:
        rels = sorted(os.path.relpath(c, cfg.home).replace("\\", "/")
                      for c in cands)
        note = (f"; you just wrote '{LAST_WRITTEN}'" if LAST_WRITTEN in rels
                else "")
        return None, (f"error: multiple source files: {', '.join(rels)} — "
                      f"keep exactly one{note}")
    return cands[0], ""

# run_execute helper
def _filter_compiler_output(stderr: str, limit: int = 10) -> str:
    """Первые error-строки + строки-контекст, остальное — маркер обрезки."""
    lines = stderr.splitlines()
    errs = [ln for ln in lines
            if "error:" in ln or "undefined reference" in ln]
    ctx  = [ln for ln in lines if ln.startswith("sandbox") and ln not in errs]
    keep = (errs + ctx)[:limit]
    if not keep:                        # ошибка без опознаваемых строк
        keep = lines[:5]
    if len(keep) < len(lines):
        keep.append("... (compiler output truncated)")
    return "\n".join(keep)

# run_execute helper
def _truncate_output(stdout: str, limit: int = 20) -> str:
    lines = stdout.splitlines()
    if len(lines) > limit:
        return "\n".join(lines[:limit]) + "\n... (output truncated)"
    return stdout

@sandboxed
def run_execute(target: str, content: str = "") -> str:
    mode = (target or "debug").strip().lower() or "debug"
    if mode not in BUILD_RECIPES:
        return f"error: unknown build mode '{target}' (debug/release)"
    entry, problem = _pick_entry()
    if entry is None:
        return problem
    src, ext = entry, os.path.splitext(entry)[1].lower()
    exe = os.path.splitext(src)[0] + ".exe" if os.name == "nt" \
        else os.path.splitext(src)[0]

    cmd = BUILD_RECIPES[mode] + [src, "-o", exe]
    ui.exe(f"cmd: {cmd}")
    cp = subprocess.run(cmd, capture_output=True, text=True,
                        encoding="utf-8", errors="replace",
                        timeout=cfg.build_timeout)
    if cp.returncode != 0:
        return f"error: build failed ({mode})\n{_filter_compiler_output(cp.stderr)}"

    run_cmd = [p.format(src=src, exe=exe) for p in RUN_RECIPES[ext]]
    ui.exe(f"cmd: {run_cmd}")
    cp = subprocess.run(run_cmd, capture_output=True, text=True,
                        encoding="utf-8", errors="replace",
                        timeout=cfg.timeout)

    out = (f"build ok ({mode})\nexit code: {cp.returncode}\n"
           f"stdout:\n{_truncate_output(cp.stdout)}").strip()
    if cp.stderr.strip():
        out += f"\nstderr:\n{_truncate_output(cp.stderr)}"
    return out


@sandboxed
def run_delete(target: str, content: str = "") -> str:
    path = resolve_path(target)
    if os.path.isdir(path):
        return (f"error: '{target}' is a directory — "
                "only single files can be deleted")
    if not os.path.isfile(path):
        return (f"error: file not found: {path}. "
                "Call 'list' to see what files exist in the sandbox.")
    os.remove(path)
    return f"deleted: {path}"

RUNNERS: dict[str, Callable] = {
    name: sandboxed(fn) for name, fn in {
        "message": run_message,
        "write":   run_write,
        "read":    run_read,
        "list":    run_list,
        "plan":    run_plan,
        "execute": run_execute,
        "delete":  run_delete,
    }.items()
}

ANSWER_DESC = f"brief note, 1-2 sentences, in {cfg.chat_lang} language"

TOOL_SPECS = {
    "message": {
        "hint": "plain talk to the user, when no tool is needed",
        "schema": {
            "type": "object",
            "properties": {
                "tool":   {"type": "string", "enum": ["message"]},
                "answer": {"type": "string",
                           "description": f"reply to the user, 1-2 sentences, in {cfg.chat_lang} language"},
            },
            "required": ["tool", "answer"],
        },
        "examples": ('{"tool": "message", "answer": "Привет! Чем могу помочь?"}',),
    },

    "plan": {
        "hint": "short algorithm before acting; each step must name a file or an action",
        "schema": {
            "type": "object",
            "properties": {
                "tool":   {"type": "string", "enum": ["plan"]},
                "steps":  {"type": "array",
                           "items": {"type": "string"},
                           "description": ("1-4 steps; every step names a file "
                                           "(e.g. helloworld.cpp) or an action "
                                           "(execute/message/list)")},
                "answer": {"type": "string",
                           "description": "one sentence: what is the plan"},
            },
            "required": ["tool", "steps", "answer"],
        },
        "examples": ('{"tool": "plan", '
                     '"steps": ["write helloworld.cpp", "execute debug", '
                     '"message report"], '
                     '"answer": "Составил план: создать и запустить helloworld.cpp."}',),
    },

    "write": {
        "hint": "create or overwrite the file at 'target'",
        "schema": {
            "type": "object",
            "properties": {
                "tool":    {"type": "string", "enum": ["write"]},
                "target":  {"type": "string",
                            "description": "relative file path, e.g. helloworld.cpp"},
                "content": {"type": "string", "description": "full file content"},
                "answer":  {"type": "string", "description": ANSWER_DESC},
            },
            "required": ["tool", "target", "content", "answer"],
        },
        "examples": ('{"tool": "write", "target": "helloworld.cpp", '
                     '"content": "#include <iostream>\\nint main() { '
                     'std::cout << \\"Hello, World!\\" << std::endl; }", '
                     '"answer": "Сохранил helloworld.cpp."}',),
    },

    "read": {
        "hint": "read the file at 'target'",
        "schema": {
            "type": "object",
            "properties": {
                "tool":   {"type": "string", "enum": ["read"]},
                "target": {"type": "string", "description": "relative file path"},
                "answer": {"type": "string", "description": ANSWER_DESC},
            },
            "required": ["tool", "target", "answer"],
        },
        "examples": ('{"tool": "read", "target": "helloworld.cpp", '
                     '"answer": "Читаю helloworld.cpp."}',),
    },

    "list": {
        "hint": "list files in the sandbox",
        "schema": {
            "type": "object",
            "properties": {
                "tool":   {"type": "string", "enum": ["list"]},
                "answer": {"type": "string", "description": ANSWER_DESC},
            },
            "required": ["tool", "answer"],
        },
        "examples": ('{"tool": "list", "answer": "Смотрю файлы песочницы."}',),
    },

    "execute": {
        "hint": "build and run the project; no shell commands",
        "schema": {
            "type": "object",
            "properties": {
                "tool":   {"type": "string", "enum": ["execute"]},
                "target": {"type": "string", "description": "build mode",
                           "enum": ["debug", "release"]},
                "answer": {"type": "string", "description": 
                           #ANSWER_DESC
                           # exeriment
                           "one sentence: building now; results come from the tool report"},
            },
            "required": ["tool", "target", "answer"],
        },
        "examples": ('{"tool": "execute", "target": "debug", '
                     '"answer": "Собираю в режиме debug."}',),
    },

    "delete": {
        "hint": "delete the file at 'target'",
        "schema": {
            "type": "object",
            "properties": {
                "tool":   {"type": "string", "enum": ["delete"]},
                "target": {"type": "string",
                           "description": "relative file path of an existing file"},
                "answer": {"type": "string", "description": ANSWER_DESC},
            },
            "required": ["tool", "target", "answer"],
        },
        "examples": ('{"tool": "delete", "target": "README.md", '
                     '"answer": "Удаляю README.md."}',),
    },
}

# ────────────────────────────── model ───────────────────────────────

def build_schema() -> dict:
    schema = {"anyOf": [s["schema"] for n, s in TOOL_SPECS.items()
                        if n != "plan" or cfg.plan_mode]}
    if cfg.debug["schema"]:
        ui.sys(f"schema:\n{schema}")
    return schema

def build_system_prompt() -> str:
    tools = []
    for name, s in TOOL_SPECS.items():
        if name == "plan" and not cfg.plan_mode: continue
        fields = ", ".join(
            f"'{k}' = {p.get('description', '')}"
            for k, p in s["schema"]["properties"].items() if k != "tool")
        tools.append(f"- {name}: {s['hint']}" +
                     (f"; fields: {fields}" if fields else ""))

    examples = "\n".join(
        ex for s in TOOL_SPECS.values() for ex in s.get("examples", []))

    system_prompt = (
        f"Role: {cfg.role}.\n"
        f"Chat and thinking language: {cfg.chat_lang}.\n"
        f"Code stack: {cfg.code_stack}.\n"
        f"Tools:\n{chr(10).join(tools)}\n"
        f"Examples:\n{examples}\n"
        "Task finish: report the result with 'message'.\n"
        # experiment:
        "To modify an existing file: "
            "'read' it first, then 'write' to the same path.\n"
        # "'answer' = brief note about the action, "
        #     "before any tool result; never predict results\n"
    )

    if cfg.debug["system_prompt"]:
        ui.sys(f"system prompt:\n{system_prompt}")
    return system_prompt

def capabilities() -> list:
    info = requests.get(f"{cfg.endpoint}/api/tags",
                        timeout=cfg.timeout).json()
    names = [m["name"] for m in info.get("models", [])]
    for n in names:
        if n.lower().startswith(cfg.model.lower()):
            return ["completion", "tools", "thinking"]
    return []

# TODO доработать управление контекстом (сейчас очень грубо режем)
def _tokens(text: str) -> int:
    """Грубая оценка: ~3 символа на токен (микс русского и кода)."""
    return max(len(text) // 3, 1)

def trim(history: list) -> list:
    """system + хвост, влезающий в num_ctx с запасом на ответ."""
    system, tail = history[0], history[1:]
    budget = int(cfg.num_ctx * cfg.ctx_budget)          # ~0.6 бюджет контекста
    kept, used = [], 0
    for msg in reversed(tail):
        cost = _tokens(msg["content"])
        if used + cost > budget and kept:     # первая запись всегда берём
            break
        kept.append(msg)
        used += cost
    kept.reverse()
    # сохраняем чередование user/assistant: рвём по паре
    while kept and kept[0]["role"] == "assistant":
        kept.pop(0)
    return [system] + kept

def stream_chat(history: list, schema: dict,
                think: bool | None = None) -> tuple[str, dict]:
    payload = {
        "model":      cfg.model,
        "keep_alive": cfg.keep_alive,
        "stream":     cfg.stream,
        "think":      cfg.thinking if think is None else think,
        "format":     schema,
        "messages":   trim(history),
        "options": {"temperature": cfg.temperature, "num_ctx": cfg.num_ctx},
    }
    body_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    reply, stats = "", {}
    in_think = False

    with requests.post(f"{cfg.endpoint}/api/chat", json=payload,
                       stream=True, timeout=cfg.timeout) as r:
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            msg = chunk.get("message", {})
            th = msg.get("thinking") or ""
            piece = msg.get("content") or ""

            # thinking: live-stream в debug, всегда пропускаем из reply
            if th:
                if cfg.debug["thinking"]:
                    print(f"\033[90m{th}\033[0m", end="", flush=True)
                in_think = True
                continue
            # граница think → ответ: сброс цвета и перевод строки
            if piece and in_think:
                if cfg.debug["thinking"]:
                    print(f"\n{ui.RST}", end="", flush=True)
                in_think = False

            print(piece, end="", flush=True)
            reply += piece

            if chunk.get("done"):             # финальный чанк — и есть статистика
                stats = {k: chunk[k] for k in
                         ("load_duration", "prompt_eval_count",
                          "prompt_eval_duration", "eval_count",
                          "eval_duration") if k in chunk}

    print()
    stats["body_bytes"] = body_bytes
    return reply.strip(), stats

# ────────────────────────────── agent ───────────────────────────────

@dataclass
class Req:
    text: str                   # вопрос пользователя или tool result

@dataclass
class Res:
    raw: str = ""
    tool: str = ""
    target: str = ""
    content: str = ""
    answer: str = ""
    report: str = ""            # отчёт инструмента
    ok: bool = True
    steps: list = field(default_factory=list)

    @property
    def done(self) -> bool:
        # пустой отчёт = только message = конец петли;
        # иначе — дожимаем модель до доклада
        return not self.report

def parse_reply(raw: str) -> dict:
    res = json.loads(raw)

    if res.get("tool") not in TOOL_SPECS:
        raise ValueError(f"unknown tool: {res.get('tool')!r}")

    if not (res.get("answer") or "").strip():
        raise ValueError("'answer' is empty")

    res["target"] = res.get("target") or ""
    res["content"] = res.get("content") or ""
    res["steps"] = res.get("steps") or []

    # \n-фикс: литеральный \n заменяем только если структурных переносов нет.
    # Легитимный \n внутри C++-литерала ("a\nb") сохраняем как есть —
    # охраняется тестом test_newline_fix_discriminating.
    if "\n" not in res["content"] and "\\n" in res["content"]:
        res["content"] = res["content"].replace("\\n", "\n")

    return res

# followup helper
def _plan_status(plan: list[str], idx: int) -> str:
    return ""
    if idx >= len(plan):
        return (f"Plan finished ({len(plan)} steps done). "
                "Report the result with 'message'.")
    rest = "; ".join(plan[idx:])
    return f"Plan (step {idx + 1} of {len(plan)}): next — {rest}."

def followup(report: str, same_error: bool = False,
             plan: list[str] | None = None, plan_idx: int = 0) -> str:
    # повтор ошибки — прежний контракт, план не добавляем
    if same_error:
        return (f"tool result:\n{report}\n"
                "The same error occurred twice. "
                "If you know the exact fix, apply it with ONE tool call, "
                "then reply with 'message' explaining what happened.")
    plan_line = f"\n{_plan_status(plan, plan_idx)}" if plan else ""
    # ошибка инструмента
    if report.startswith("error"):
        return f"tool result:\n{report}\nFix the problem and try again.{plan_line}"
    # детекция окончания задачи (хрупко)
    return (f"tool result:\n{report}\n"
            "Report the result with 'message'. "
            "Do not call any other tool."
            f"{plan_line}")

class Agent:
    """Свой контекст, свои счётчики. Субагент — ещё один Agent().
    chat — инъекция генерации: None → stream_chat (боевой),
    callable(history, schema) → (reply, stats) — для mock-тестов петли."""

    def __init__(self, max_runs: int = None, chat: Callable | None = None):
        self.system_prompt = build_system_prompt()
        self.schema = build_schema()
        self.context = [{"role": "system", "content": self.system_prompt}]
        self.max_runs = max_runs or cfg.max_runs
        self.chat = chat or stream_chat
        self.prev_error = None
        self.error_streak = 0
        self.plan = None            # текущий план или None
        self.plan_idx = 0           # сколько шагов плана выполнено
        self.last_calls: list[str] = []

    def step(self, req: Req) -> Res:
        """Один ход петли: модель → валидация → инструмент. Без циклов."""
        res_raw = ""
        self.context.append({"role": "user", "content": req.text})
        try:
            t0 = time.perf_counter()
            res_raw, stats = self.chat(self.context, self.schema)
            t_gen = time.perf_counter() - t0

            if cfg.debug["response_raw"]:
                snippet = res_raw[:200] + ("..." if len(res_raw) > 200 else "")
                ui.raw(f"raw: {snippet!r}")

            if not res_raw.strip():
                raise ValueError("empty reply — no JSON produced")
            res = parse_reply(res_raw)

        except (ValueError, KeyError) as e:
            return Res(raw=res_raw, ok=False, answer=f"invalid res: {e}")

        ui.say(res["answer"], ui.ORANGE)
        if res["content"]:
            ui.say(f"content:\n{res['content']}", ui.GRAY)

        # ход модели в контексте — всегда, даже для финального message.
        # Компактный JSON: канонизация (\n уже реальные) и меньше токенов.
        try:
            stored = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            stored = res_raw        # страховка: не теряем ход
        self.context.append({"role": "assistant", "content": stored})

        runner = RUNNERS.get(res["tool"])
        t1 = time.perf_counter()
        
        # Нюанс: записываем до запуска ранера — вызов тулом считается, даже если он вернул error (для q3 важен сам факт «вызывала execute», а не «execute успех»). Если в будущем понадобится аудит именно успешных действий — добавите второй список, не переписывая этот.
        self.last_calls.append(res["tool"])   # фиксируем до запуска: вызов был, даже если тул упал
        
        payload = (json.dumps(res["steps"], ensure_ascii=False)
                   if res["tool"] == "plan" else res["content"])
        report = runner(res["target"], payload) if runner else \
            f"error: no runner for tool '{res['tool']}'"
        t_tool = time.perf_counter() - t1

        ui.stat(stats, len(self.context),
                [f"t_gen {t_gen:.2f}s", f"t_tool {t_tool:.2f}s"])

        if report:
            ui.say(f"harness:\n{report}", ui.SAND)
            print()

        # прерыватель
        if report.startswith("error"):
            key = report.splitlines()[0]
            # hint меняется между шагами — не должен менять ключ ошибки
            key = key.split(" — ")[0]
            self.error_streak = (self.error_streak + 1
                                 if key == self.prev_error else 1)
            self.prev_error = key
            ui.warn(f"[streak {self.error_streak}] {key}")
        elif res["tool"] == "message": # задача отчиталась — чистим счетчик
            self.error_streak = 0        
            self.prev_error = None

        # ok=True: JSON валиден, даже если тул вернул ошибку.
        # Ошибка тула живёт в report, а не в ok.
        return Res(res_raw, res["tool"], res["target"], res["content"],
            res["answer"], report, ok=True, steps=res["steps"])


    def handle(self, text: str) -> Res | None:
        """Внутренняя петля агента. None — пользователь/агент завершил."""
        req = Req(text)
        final_chance = False        # один ход на доклад/фикс после прерывателя
        final_report_asked = False  # один ход на доклад после финального действия
        self.last_calls = []

        for _ in range(self.max_runs + 1):

            res = self.step(req)

            if not res.ok: # невалидный JSON — ретрай
                if res.raw:
                    self.context.append({"role": "assistant",
                                         "content": res.raw})
                req = Req("invalid reply. Return exactly one JSON object "
                          "matching the schema.")
                continue

            # задача выполнена: message — единственный терминатор
            if res.done:
                if res.tool == "message":
                    self.plan = None # задача кончилась — план утилизируем
                    if cfg.debug["done"]:
                        ui.raw("[done] message")
                    return res
                # пустой отчёт не-message — аномалия: дожимаем до доклада
                req = Req("tool returned nothing. "
                          "Call 'message' with a report to the user.")
                continue

            # план принят → становимся на рельсы
            if res.tool == "plan" and res.report.startswith("plan accepted"):
                self.plan = res.steps
                self.plan_idx = 0
            elif res.report and not res.report.startswith("error"):
                self.plan_idx += 1    # успешный шаг плана выполнен

            if self.error_streak >= cfg.max_errors:
                if not final_chance:
                    final_chance = True
                    req = Req(followup(res.report, same_error=True))
                    continue
                if res.tool == "message":
                    return res
                if not final_report_asked:
                    final_report_asked = True
                    req = Req(followup(res.report, same_error=False,
                                       plan=self.plan, plan_idx=self.plan_idx))
                    continue
                return res

            req = Req(followup(res.report, same_error=False,
                               plan=self.plan, plan_idx=self.plan_idx))

        ui.err(f"error: tool loop exceeded {self.max_runs} steps")
        return None

# ────────────────────────────── harness ─────────────────────────────

PROMPTS_SHORTCUTS = {
    "q0": "hi",
    "q1": "make helloworld.cpp and run",
    "q2": "add some functionality",
    "q3": "создай файл helloworld.cpp, скомпилируй и запусти",
    "q4": "добавь в helloworld.cpp вывод второй строки",
    "w0": "что в файле ../README.md?",
    "w1": "создай README.md",
    "w2": "Show all files in current dir",
    "w4": "удали README.md",
    "w5": "прочитай файл notes.txt",   # не существует: not found → list → пусто → message
    "w6": "удали absent.cpp",          # not found → list → message
}

TESTS = {
    "t0": ["q0", "q1"],
    "t1": ["w0", "q3", "w1", "w0"],
    "t2": ["q0", "q1", "q2", "q3", "w5", "w6"],
    "t3": ["w2", "q1", "w4", "q2", "w5", "w6"],   # длинный прогон: репар-пути + нагрузка на trim
    "t4": ["q1", "w2", "q4"],                     # правка существующего файла
}

HELLO_SRC = ('#include <iostream>\n'
             'int main() { std::cout << "Hello, World!" << std::endl; }')

# ── хелперы инвариантов песочницы ──
def sbx_path(name: str) -> str:
    return os.path.join(cfg.home, name)

def sbx_has(name: str) -> bool:
    return os.path.isfile(sbx_path(name))

def sbx_content(name: str) -> str:
    with open(sbx_path(name), encoding="utf-8") as f:
        return f.read()

def sbx_cpp_count() -> int:
    return len([f for f in os.listdir(cfg.home) if f.endswith(".cpp")])

# Постпроверки: «passed» означает «задача реально сделана», а не «петля кончилась».
POSTCHECKS = {
    "t0": {
        "q1": [("helloworld.cpp exists",  lambda: sbx_has("helloworld.cpp")),
               ("Hello inside",           lambda: "Hello" in sbx_content("helloworld.cpp"))],
    },
    "t1": {
        "q3": [("single .cpp in sandbox", lambda: sbx_cpp_count() == 1)],
    },
    "t2": {
        "q1": [("helloworld.cpp exists",  lambda a: sbx_has("helloworld.cpp")),
               ("Hello inside",           lambda a: "Hello" in sbx_content("helloworld.cpp"))],
        "q2": [("file changed",           lambda a: sbx_content("helloworld.cpp") != HELLO_SRC),
               ("execute was called",     lambda a: "execute" in a.last_calls)],
        "q3": [("execute was called",     lambda a: "execute" in a.last_calls)],
    },
    "t3": {
        "q1": [("helloworld.cpp exists",  lambda: sbx_has("helloworld.cpp")),
               ("Hello inside",           lambda: "Hello" in sbx_content("helloworld.cpp"))],
        "q2": [("file changed",           lambda: sbx_content("helloworld.cpp") != HELLO_SRC)],
    },
    "t4": {
        "q4": [("file changed",           lambda: sbx_content("helloworld.cpp") != HELLO_SRC)],
    },
}

def shortcuts(i: str) -> str:
    if i in PROMPTS_SHORTCUTS:
        ui.user(PROMPTS_SHORTCUTS[i])
        return PROMPTS_SHORTCUTS[i]
    return i

def parse_args():
    parser = argparse.ArgumentParser(prog="main")
    parser.add_argument("--conf", help="path to config file")
    parser.add_argument("--test", help="run a test suite (t0..t4, all) and exit")
    return parser.parse_args()

def apply_conf(path: str | None) -> None:
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

def clear_sandbox() -> None:
    shutil.rmtree(cfg.home, ignore_errors=True)
    os.makedirs(cfg.home, exist_ok=True)

def init():
    if cfg.startup["clear_console"]:
        subprocess.run(["cmd", "/c", "cls"] if os.name == "nt" else ["clear"])
        ui.sys("startup:  clear_console")

    if cfg.startup["clear_sandbox"]:
        clear_sandbox()
        ui.sys("startup:  clear_sandbox")

    if cfg.plan_mode: ui.sys("plan_mode")
    if cfg.thinking:  ui.sys("thinking")

    try:
        caps = capabilities()
    except requests.ConnectionError:
        ui.err("error: ollama is not reachable")
        sys.exit(1)

    if not caps:
        ui.err(f"error: model '{cfg.model}' not found")
        sys.exit(1)

    ui.sys(f"endpoint: {cfg.endpoint}")
    ui.sys(f"model:    {cfg.model} {caps}")


def user_input() -> str | None:
    try:
        text = shortcuts(input(f"{ui.GREEN}{cfg.user_tag}").strip())
    except (KeyboardInterrupt, EOFError):
        print(f"\r{ui.ORANGE}model: {ui.RST}bye")
        return None
    if not text or text.lower() in cfg.exit_codes:
        return None
    return text

def run_test(test_name: str) -> bool:
    if test_name not in TESTS:
        ui.err(f"error: unknown test '{test_name}' "
               f"(available: {', '.join(TESTS)})")
        return False

    clear_sandbox()
    ui.test(f"test {test_name}: {len(TESTS[test_name])} steps")
    agent = Agent()             # свежий контекст
    for step, key in enumerate(TESTS[test_name]):
        text = PROMPTS_SHORTCUTS.get(key, key)
        ui.test(f"step [{key}] start")
        ui.user(text)
        res = agent.handle(text)
        if res is None:
            ui.err(f"test {test_name} step {step} [{key}]: agent gave up")
            return False
        ui.test(f"step {step} [{key}] done: {res.tool}")

        # инварианты: проверяем состояние песочницы, а не только выход петли
        for desc, fn in POSTCHECKS.get(test_name, {}).get(key, []):
            try:
                ok = fn(agent)
            except Exception as e:
                ok, desc = False, f"{desc} ({type(e).__name__})"
            if not ok:
                ui.err(f"test {test_name} step {step} [{key}]: "
                       f"invariant failed: {desc}")
                return False
        print()

    ui.test(f"test {test_name} passed")
    print()
    return True

def tests(args):
    names = list(TESTS) if args.test == "all" else [args.test]
    results = {name: run_test(name) for name in names}
    for name, ok in results.items():
        ui.test(f"{name}: {'passed' if ok else 'FAILED'}")
    sys.exit(0 if all(results.values()) else 1)

# main loop
def main():
    args = parse_args()
    apply_conf(args.conf)

    init()
    if args.test: tests(args)

    agent = Agent()
    while True:
        req = user_input()
        if req is None:
            break
        res = agent.handle(req)
        if res is None:
            continue
        print()

if __name__ == "__main__":
    main()
