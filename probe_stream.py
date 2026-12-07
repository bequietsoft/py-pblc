# probe_stream.py
import requests, json, main

HISTORY = [
    {"role": "system", "content": main.build_system_prompt()},
    {"role": "user", "content": "make helloworld.cpp and run"},
]

for think in (False, True):
    payload = {
        "model":      main.cfg.model,
        "stream":     True,
        "think":      think,
        "keep_alive": main.cfg.keep_alive,
        "messages":   HISTORY,
        "tools":      main.make_tools(),
        "options":    {"temperature": main.cfg.temperature,
                       "num_ctx":     main.cfg.num_ctx},
    }
    thinking, content, calls = "", "", []
    with requests.post(f"{main.cfg.endpoint}/api/chat", json=payload,
                       stream=True, timeout=60) as r:
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line).get("message", {})
            thinking += msg.get("thinking") or ""
            content  += msg.get("content") or ""
            calls.extend(msg.get("tool_calls") or [])
    print(f"think={think}: thinking={len(thinking)}B, "
          f"content={len(content)}B, "
          f"think_tag={'yes' if '<think' in content else 'no'}, "
          f"calls={[c['function']['name'] for c in calls]}")
