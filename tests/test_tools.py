import os
import shutil
import json

from types import SimpleNamespace

import main

def fresh_sandbox():
    shutil.rmtree(main.cfg.home, ignore_errors=True)
    os.makedirs(main.cfg.home)

def test_write_read_roundtrip():
    fresh_sandbox()
    r = main.run_write("a.txt", "hello")
    assert r.startswith("saved"), r
    r = main.run_read("a.txt")
    assert "hello" in r, r

def test_identical_write_rejected():
    fresh_sandbox()
    main.run_write("a.txt", "hello")
    r = main.run_write("a.txt", "hello")
    assert r.startswith("error:"), r
    assert "identical" in r, r

def test_escape_sandbox_rejected():
    fresh_sandbox()
    r = main.run_write("../evil.txt", "x")
    assert r.startswith("error:"), r
    r = main.run_read("../../etc/passwd")
    assert r.startswith("error:"), r
    assert not os.path.exists("evil.txt"), "файл записался снаружи песочницы"

def test_absolute_path_behavior():      # документирует решение №5
    fresh_sandbox()
    main.run_write("/sub/x.txt", "v")
    r = main.run_read("sub/x.txt")
    assert r.startswith("file"), r      # абсолютный путь тихо внутрь песочницы

def test_list_hides_artifacts():
    fresh_sandbox()
    main.run_write("main.cpp", "int main(){}")
    open(main._sbx_path("main.exe"), "wb").close()
    r = main.run_list("")
    assert "main.cpp" in r, r
    assert "main.exe" not in r, r

def test_pick_entry_and_execute():
    fresh_sandbox()
    r = main.run_execute("debug")
    assert r.startswith("error:"), r            # пустая песочница
    main.run_write("a.cpp", "int main(){}")
    main.run_write("b.cpp", "int main(){}")
    r = main.run_execute("debug")
    assert "multiple source files" in r, r
    os.remove(main._sbx_path("b.cpp"))
    r = main.run_execute("debug")
    assert "build ok" in r, r

def test_plan_validation():
    main.clear_sandbox()
    # валидный план принимается
    r = main.run_plan(steps=["write helloworld.cpp", "execute debug"])
    assert r == "plan accepted (2 steps)", r
    # кривые входы
    for bad, why in (([], "empty"), (["a"] * 5, "too many"),
                     ("not a list", "wrong type"), (None, "None")):
        assert main.run_plan(steps=bad).startswith("error:"), why
    # декоративный план — отвергнут с диагнозом
    r = main.run_plan(steps=["do something great", "finish the task"])
    assert "must start with a tool name" in r, r
    # сигнатура execute — только debug/release
    assert "'execute' takes 'debug' or 'release'" in \
        main.run_plan(steps=["execute build"]), "execute arg"
    # write без имени файла
    assert "must name a file" in main.run_plan(steps=["write"]), "write file"


def _resp(content="", calls=()):
    return {"content": content,
            "calls": [{"id": f"c{i}", "name": n, "args": a}
                      for i, (n, a) in enumerate(calls)],
            "stats": {}}


def test_plan_loop_mock():
    """Новый транспорт: план → write → execute → финальный доклад (без тула).
    Проверяет Res.calls и закрытость tool_call_id."""
    main.clear_sandbox()
    seq = [
        _resp(calls=[("plan", {"steps": ["write helloworld.cpp",
                                         "execute debug"],
                               "answer": "План."})]),
        _resp(calls=[("write", {"target": "helloworld.cpp",
                                "content": "int main(){}",
                                "answer": "Сохранил."})]),
        _resp(calls=[("execute", {"target": "debug"})]),
        _resp(content="Готово: Hello, World!"),
    ]
    agent = main.Agent(chat=lambda msgs, tools: seq.pop(0))
    res = agent.handle("make helloworld.cpp and run")

    assert res.done and res.tool is None, res
    assert res.calls == ["plan", "write", "execute"], res.calls
    assert main._sbx_has("helloworld.cpp")
    # каждый tool_call закрыт tool-сообщением — контракт API соблюдён
    tool_msgs = [m for m in agent.context if m["role"] == "tool"]
    assert len(tool_msgs) == 3, tool_msgs
    assert all(m["tool_call_id"] for m in tool_msgs), tool_msgs

def test_give_up_loop_mock():
    """Ошибка повторяется весь бюджет: ok=False, ровно budget+1 опросов."""
    main.clear_sandbox()
    counter = {"n": 0}
    def chat(msgs, tools):
        counter["n"] += 1
        return _resp(calls=[("read", {"target": "nope.txt"})])
    agent = main.Agent(chat=chat, max_runs=3)
    res = agent.handle("read nope.txt")

    assert res is not None and not res.ok, res
    assert counter["n"] == agent.max_runs + 1, counter
    assert res.calls == ["read"] * (agent.max_runs + 1), res.calls

def test_malformed_tool_call_retry():
    """Протухший синтаксис = невыполненный дефолт-инвариант: отбой по бюджету."""
    main.clear_sandbox()
    counter = {"n": 0}
    def chat(msgs, tools):
        counter["n"] += 1
        return {"content": "<function=write><parameter=target>x.cpp</parameter>",
                "calls": [], "stats": {}}
    agent = main.Agent(chat=chat, max_runs=3)
    res = agent.handle("write x.cpp")

    assert res is not None and not res.ok, res
    assert counter["n"] == agent.max_runs + 1, counter
    joined = " ".join((m.get("content") or "") for m in agent.context)
    assert "malformed tool-call markup" in joined, joined

def _malformed() -> dict:
    return {"content": "<function=write><parameter=target>x.cpp</parameter>",
            "calls": [], "stats": {}}
def test_malformed_then_recover():
    """Один протухший вызов → модель переделывает → задача доводится до конца."""
    main.clear_sandbox()
    seq = [
        _malformed(),
        _resp(calls=[("write", {"target": "x.cpp", "content": "int main(){}"})]),
        _resp(content="Создал файл."),
    ]
    agent = main.Agent(chat=lambda msgs, tools: seq.pop(0), max_runs=3)
    res = agent.handle("write x.cpp")

    assert res.done, res
    assert res.calls == ["write"], res.calls            # guard не попал в счёт вызовов
    assert main._sbx_has("x.cpp")
    
    joined = " ".join((m.get("content") or "") for m in agent.context)

    # assert "malformed tool call" in joined, joined
    assert "malformed tool-call markup" in joined, joined




ALL_TESTS = [
    test_write_read_roundtrip,
    test_identical_write_rejected,
    test_escape_sandbox_rejected,
    test_absolute_path_behavior,
    test_list_hides_artifacts,
    test_pick_entry_and_execute,
    test_plan_validation,
    test_plan_loop_mock,
    test_give_up_loop_mock,
    test_malformed_tool_call_retry,
    test_malformed_then_recover
]

for t in ALL_TESTS:
    t()
    print(f"ok: {t.__name__}")
print("passed")
