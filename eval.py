import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"), timeout=30)
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")
CATEGORIES = ("Billing", "Technical", "Account")


def load_prompt(version, **variables):
    with open(f"prompts/classifier_{version}.txt", encoding="utf-8") as f:
        text = f.read()
    for key, value in variables.items():
        text = text.replace("{" + key + "}", value)
    return text


def run_eval(version):
    with open("golden.jsonl", encoding="utf-8") as f:
        golden = [json.loads(line) for line in f if line.strip()]

    correct = 0
    for i, row in enumerate(golden, start=1):
        try:
            resp = client.chat.completions.create(
                model=MODEL, temperature=0, max_tokens=50,
                messages=[{"role": "user",
                           "content": load_prompt(version, ticket=row["ticket"])}])
            answer = resp.choices[0].message.content.strip()
        except Exception as e:
            answer = f"[error: {type(e).__name__}]"
        found = [c for c in CATEGORIES if c.lower() in answer.lower()]
        ok = found == [row["expected"]]
        correct += ok
        if not ok:
            print(f"  [{version}] #{i} {row['ticket']!r} expected={row['expected']} got={answer[:50]!r}")
    return correct, len(golden)


if __name__ == "__main__":
    versions = sys.argv[1:] or ["v1", "v2"]
    parts = []
    for v in versions:
        c, n = run_eval(v)
        parts.append(f"{v}: {c}/{n} ({round(100 * c / n)}%)")
    print(" | ".join(parts))