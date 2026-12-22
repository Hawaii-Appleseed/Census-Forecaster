"""Ask Claude the questions in ``tests/tax_law/questions.yaml`` and mark what it says.

    python -m tax_law quiz                      # about a minute and a half; uses the ``claude`` command line, so not in CI
    python -m tax_law quiz --only pension

The unit tests show that the lookup puts the answer in front of the reader. This shows that Claude looks, reads it right
and admits what is not held. Run it after a change to the skill, the lookup or its output. Marking is by pattern: read a
miss before believing it.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from tax_law.corpus import HERE

ROOT = HERE.parent
QUESTIONS = ROOT / "tests" / "tax_law" / "questions.yaml"
AT_ONCE = 6
SECONDS = 240


def questions() -> list[dict]:
    return yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))


def misses(q: dict, answer: str) -> list[str]:
    """What the answer lacks, or says and should not."""
    return ([f"does not say /{p}/" for p in q["says"] if not re.search(p, answer, re.I)]
            + [f"says /{p}/" for p in q.get("never", ()) if re.search(p, answer, re.I)])


def ask(q: dict, model: str) -> tuple[str, bool]:
    """``(answer, whether it ran the lookup)``."""
    prompt = f"{q['ask']}\n\n(The Census-Forecaster clone to use is {ROOT}. Answer in a few sentences.)"
    cmd = [os.environ.get("CLAUDE_BIN") or "claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose",
           "--allowedTools", "Skill", "Bash(uv run --no-sync --directory:*)", "--disallowedTools", "WebSearch", "WebFetch", "Edit", "Write"]
    try:
        done = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=SECONDS, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return f"(no answer in {SECONDS} seconds)", False
    answer, looked = done.stderr.strip()[:300], False
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            answer = str(event.get("result", ""))
        for part in (event.get("message") or {}).get("content", []) if event.get("type") == "assistant" else []:
            looked |= part.get("type") == "tool_use" and "-m tax_law" in json.dumps(part.get("input", {}))
    return answer, looked


def run(only: str = "", model: str = "sonnet", out: str | None = None) -> int:
    asked = [q for q in questions() if only.lower() in q["ask"].lower()]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        answers = list(pool.map(lambda q: ask(q, model), asked))
    rows = [{"ask": q["ask"], "answer": a, "looked": looked or q.get("held") is False, "misses": misses(q, a)} for q, (a, looked) in zip(asked, answers, strict=True)]
    for r in rows:
        if r["misses"] or not r["looked"]:
            print(f"- {r['ask']}\n    {'; '.join(r['misses']) or 'right'}{'' if r['looked'] else '; DID NOT LOOK IT UP'}\n    {r['answer'][:500]}")
    if out:
        Path(out).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    right = sum(not r["misses"] for r in rows)
    print(f"{right} of {len(rows)} right; {sum(r['looked'] for r in rows)} looked it up")
    return 0 if right == len(rows) else 1
