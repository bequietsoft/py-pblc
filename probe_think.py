# probe_think.py
import requests, json, main

HISTORY = [
    {"role": "system", "content": main.build_system_prompt()},
    {"role": "user", "content": "make helloworld.cpp and run"},
]
TOOLS = main.make_tools()

for think in (False, True):
    payload = {
        "model":      main.cfg.model,
        "stream":     False,
        "think":      think,
        "keep_alive": main.cfg.keep_alive,
        "messages":   HISTORY,
        "tools":      TOOLS,
        "options":    {"temperature": main.cfg.temperature,
                       "num_ctx":     main.cfg.num_ctx},
    }
    m = requests.post(f"{main.cfg.endpoint}/api/chat",
                      json=payload, timeout=60).json()["message"]

    thinking = m.get("thinking") or ""
    content  = m.get("content") or ""
    calls    = m.get("tool_calls") or []

    print(f"think={think}  |  message keys: {sorted(m.keys())}")
    print(f"  thinking_field: {len(thinking)}B"
          f"{' | ' + thinking[:120] if thinking else ''}")
    print(f"  content: {len(content)}B "
          f"think_tag={'yes' if '<think' in content else 'no'}")
    if content:
        print(f"  head: {content[:120]!r}")
    print(f"  tool_calls: {[c['function']['name'] for c in calls]}")
    print()
