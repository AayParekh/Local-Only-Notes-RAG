"""llm.py - small helpers around local Ollama models, shared by the answer path, the evaluation and the tag scripts."""
import re
import sys

import ollama

NUM_CTX = 8192


def ask(client, model, system, user, state, schema, temperature):
    """One chat call with JSON output forced by `schema`; returns the reply text without any <think> block.
    state: {"think_arg": True}, shared across calls; set to False once a model rejects the `think` argument."""
    kwargs = dict(model=model, format=schema, options={"temperature": temperature, "num_ctx": NUM_CTX},
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    if state["think_arg"]:
        kwargs["think"] = False   # KB:GOTCHA thinking mode ran for minutes in generate.py; a model without it may reject the argument
    try:
        r = client.chat(**kwargs)
    except ollama.ResponseError as e:
        if not (state["think_arg"] and "think" in str(e).lower()):
            raise
        state["think_arg"] = False
        del kwargs["think"]
        r = client.chat(**kwargs)
    return re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).strip()


def ensure_local(client, name):
    # KB:PRIVACY a cloud-tagged model sends the prompt (note text) to a hosted service; this project never does that.
    if "cloud" in name.lower():
        sys.exit(f"{name!r} looks like a cloud model: note text would leave this laptop. Pick a local model.")
    installed = [m.model for m in client.list().models]
    if name not in installed and f"{name}:latest" not in installed:
        sys.exit(f"model {name!r} is not installed. Installed: {', '.join(installed)}. "
                 f"Pull it with `ollama pull {name}` or pass --model.")
    if getattr(client.show(name), "remote_host", None):
        sys.exit(f"{name!r} runs on a remote host: note text would leave this laptop. Pick a local model.")


# KB:GOTCHA on 16 GB the answer model (~6 GB) may still be resident (Ollama keeps models ~5 min); unload it first.
def unload_others(client, keep):
    try:
        loaded = [m.model for m in client.ps().models]
    except Exception:   # an older Ollama without /api/ps: nothing to do
        return
    for m in loaded:
        if m not in (keep, f"{keep}:latest"):
            client.generate(model=m, prompt="", keep_alive=0)   # empty prompt + keep_alive 0 = unload
            print(f"unloaded {m} from memory")
