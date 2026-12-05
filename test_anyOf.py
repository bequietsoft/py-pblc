import requests

schema = {
    "anyOf": [
        {"type": "object",
         "properties": {"tool":   {"type": "string", "enum": ["write"]},
                        "target": {"type": "string"},
                        "content": {"type": "string"}},
         "required": ["tool", "target", "content"]},
        {"type": "object",
         "properties": {"tool":   {"type": "string", "enum": ["message"]},
                        "answer": {"type": "string"}},
         "required": ["tool", "answer"]},
    ]
}
r = requests.post("http://localhost:11434/api/chat", json={
    "model": "lfm3:1.7b", "stream": False, "format": schema,
    "messages": [{"role": "user", "content": "Say hello"}],
})
print(r.status_code)
print(r.json().get("message", {}).get("content"))