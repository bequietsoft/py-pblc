import os
import shutil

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

ALL_TESTS = [
    test_write_read_roundtrip,
    test_escape_sandbox_rejected,
    test_absolute_path_behavior,
    test_list_hides_artifacts,
    test_pick_entry_and_execute,
    test_newline_fix_discriminating,
]

for t in ALL_TESTS:
    t()
    print(f"ok: {t.__name__}")
print("passed")
