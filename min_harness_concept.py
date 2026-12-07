# minimal harness concept

import json
from pathlib import Path

from openai import OpenAI

MODEL = "lfm3:1.7b"
# MODEL = "qwen3.5:4b"
EP = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
HOME = "sandbox"


def resolve_path(target: str) -> Path:
    target = (target or "").replace("\\", "/").strip("/")
    parts = [p for p in target.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError("target must be a file path")
    if ".." in parts:
        raise ValueError(f"path '{target}' escapes sandbox. "
                         f"Files live inside '{HOME}/' only.")
    if parts[0] == HOME:
        parts = parts[1:]
    return Path(HOME, *parts)

def list_files(path: str = ".") -> str:
    base = Path(HOME) if path in ("", ".", "/") else resolve_path(path)
    if base.is_file():
        raise NotADirectoryError(f"'{path}' is a file, not a directory")
    if not base.exists():
        raise FileNotFoundError(f"directory not found: {path}")
    entries = sorted(base.iterdir(), key=lambda p: (p.is_file(), p.name))
    if not entries:
        return "directory is empty"
    return "\n".join(f"{p.name}/" if p.is_dir()
                     else f"{p.name} ({p.stat().st_size} B)"
                     for p in entries)

def read_file(path: str) -> str:
    f = resolve_path(path)
    if f.is_dir():
        raise IsADirectoryError(f"'{path}' is a directory")
    if not f.exists():
        raise FileNotFoundError(f"file not found: {path}")
    return f"file: {f}\n{f.read_text(encoding='utf-8', errors='replace')}"

def create_path(path: str, is_file: bool, content: str = "") -> str:
    target = resolve_path(path)
    if target.exists():
        raise FileExistsError(f"путь уже существует: {path}")
    if is_file:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as file:
            file.write(content)
        return f"Создан файл: {path}"
    target.mkdir(parents=True)
    return f"Создана директория: {path}"

TOOL_FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "create_path": create_path,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                f"Список файлов и папок внутри песочницы {HOME}/. "
                "Не вызывай перед чтением файла с уже известным путём."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": f"Путь к директории внутри песочницы {HOME}/. "
                                            "Пустая строка или '.' — корень песочницы."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": f"Читает файл внутри песочницы {HOME}/ по относительному пути.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": "Путь к файлу внутри песочницы."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_path",
            "description": f"Создаёт файл или директорию внутри песочницы {HOME}/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": "Путь внутри песочницы."},
                    "is_file": {"type": "boolean",
                                "description": "true — файл, false — директория."},
                    "content": {"type": "string",
                                "description": "Содержимое файла (если is_file=true)."},
                },
                "required": ["path", "is_file"],
            },
        },
    },
]

def run_tool(call) -> dict:
    name = call.function.name
    try:
        args = json.loads(call.function.arguments or "{}")
        fn = TOOL_FUNCTIONS.get(name)
        if fn is None:
            raise ValueError(f"unknown tool: {name}")
        result = fn(**args)
    except Exception as e:
        result = f"error: {type(e).__name__}: {e}"
    print(f"[tool] {name}: {result[:120]}")
    return {"role": "tool", "tool_call_id": call.id, "content": result}

def get_llm_response(messages: list[dict]):
    response = EP.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        temperature=0,
        max_tokens=32768,
        reasoning_effort="none",
    )
    message = response.choices[0].message
    messages.append(message.model_dump(exclude_none=True))
    return message

def run_agent(messages: list[dict]) -> None:
    i = 1
    while True:
        message = get_llm_response(messages)
        if not message.tool_calls:
            print(f"Agent: {message.content or ''}")
            print(f"{i}:[ ... ]")
            i += 1
            return
        for call in message.tool_calls:
            messages.append(run_tool(call))

def main() -> None:
    system_prompt = f"Ты кодинг агент. Работай только внутри папки {HOME}/.\n"
    context = [{"role": "system", "content": system_prompt}]
    while True:
        question = input("\nUser: ").strip()
        context.append({"role": "user", "content": question})
        run_agent(context)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Agent: Bye!")
