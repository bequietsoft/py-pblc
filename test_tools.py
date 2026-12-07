import os
import shutil
import json

import main

def fresh_sandbox():
    shutil.rmtree(main.cfg.home, ignore_errors=True)
    os.makedirs(main.cfg.home)

def test_write_read_roundtrip():
    fresh_sandbox()
    r = main.run_write("a.txt", "hello")
    assert r.startswith("saved:"), r
    r = main.run_read("a.txt")
    assert "hello" in r, r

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
    assert r.startswith("file:"), r     # абсолютный путь тихо внутрь песочницы

def test_list_hides_artifacts():
    fresh_sandbox()
    main.run_write("main.cpp", "int main(){}")
    open(main.sbx_path("main.exe"), "wb").close()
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
    os.remove(main.sbx_path("b.cpp"))
    r = main.run_execute("debug")
    assert "build ok" in r, r

def test_newline_fix_discriminating():
    # Структурный перенос уже реальный, \n внутри строки C++ — легитимный:
    # правильный код НЕ трогает его (старый безусловный фикс ломал строку).
    raw = ('{"tool":"write","target":"a.cpp",'
           '"content":"#include <iostream>\\nint main() { '
           'std::cout << \\"a\\\\nb\\"; }",'
           '"answer":"ok"}')
    c = main.parse_reply(raw)["content"]
    assert "#include <iostream>\n" in c, repr(c)   # структурный перенос жив
    assert 'cout << "a\\nb";' in c, repr(c)        # литерал \n уцелел

def test_plan_validation():
    main.clear_sandbox()
    # валидный план принимается
    r = main.run_plan("", json.dumps(["write helloworld.cpp",
                                   "execute debug", "message report"]))
    assert r == "plan accepted (3 steps)", r
    # пустой и кривой контент
    for bad in ("", "not json", json.dumps("single string"),
                json.dumps([]), json.dumps(["a"] * 5)):
        assert main.run_plan("", bad).startswith("error:"), bad
    # декоративный план без имён/действий — отвергнут
    r = main.run_plan("", json.dumps(["do something great", "finish the task"]))
    assert "does not name a file" in r, r

def test_plan_loop_mock():
    """FakeChat: план → write → execute → message. Проверяет трекинг шагов
    и статус плана в followup — без реальной модели."""
    main.clear_sandbox()
    user_msgs = []
    def fake_chat(history, schema):
        if history[-1]["role"] == "user":
            user_msgs.append(history[-1]["content"])
        n = len(user_msgs)
        if n == 1:
            return ('{"tool":"plan","steps":["write helloworld.cpp",'
                    '"execute debug","message report"],'
                    '"answer":"План готов."}', {})
        if n == 2:
            return ('{"tool":"write","target":"helloworld.cpp","content":'
                    '"#include <iostream>\\nint main() { std::cout << '
                    '\\"Hello, World!\\" << std::endl; }",'
                    '"answer":"Сохранил."}', {})
        if n == 3:
            return ('{"tool":"execute","target":"debug",'
                    '"answer":"Собираю."}', {})
        return '{"tool":"message","answer":"Готово: Hello, World!"}', {}

    agent = main.Agent(chat=fake_chat)
    res = agent.handle("make helloworld.cpp and run")
    assert res is not None and res.tool == "message", res
    assert main.sbx_has("helloworld.cpp")
    assert "step 2 of 3" in user_msgs[2], user_msgs[2]      # после write
    assert "step 3 of 3" in user_msgs[3], user_msgs[3]      # после execute
    assert "message report" in user_msgs[3], user_msgs[3]   # следующий шаг назван

    # сценарий 2: план из двух шагов без message → после execute «Plan finished»
    main.clear_sandbox()
    user_msgs.clear()
    def fake_chat2(history, schema):
        if history[-1]["role"] == "user":
            user_msgs.append(history[-1]["content"])
        n = len(user_msgs)
        if n == 1:
            return ('{"tool":"plan","steps":["write helloworld.cpp",'
                    '"execute debug"],"answer":"План короткий."}', {})
        if n == 2:
            return ('{"tool":"write","target":"helloworld.cpp","content":'
                    '"int main(){}","answer":"Сохранил."}', {})
        if n == 3:
            return ('{"tool":"execute","target":"debug",'
                    '"answer":"Собираю."}', {})
        return '{"tool":"message","answer":"Готово."}', {}

    agent2 = main.Agent(chat=fake_chat2)
    res2 = agent2.handle("make helloworld.cpp and run")
    assert res2 is not None and res2.tool == "message", res2
    assert "Plan finished" in user_msgs[3], user_msgs[3]    # после execute


ALL_TESTS = [
    test_write_read_roundtrip,
    test_escape_sandbox_rejected,
    test_absolute_path_behavior,
    test_list_hides_artifacts,
    test_pick_entry_and_execute,
    test_newline_fix_discriminating,
    test_plan_validation,
    test_plan_loop_mock
]

for t in ALL_TESTS:
    t()
    print(f"ok: {t.__name__}")
print("passed")
