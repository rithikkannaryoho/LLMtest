import os
from dataclasses import dataclass
from typing import Literal, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"), timeout=30)
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")


class TicketInfo(BaseModel):
    customer_name: str
    product: str
    issue_type: Literal["Billing", "Technical", "Account", "Other"]
    urgency: int = Field(ge=1, le=5)
    summary: str


@dataclass
class Result:
    success: bool
    ticket: Optional[TicketInfo]
    attempts: int
    error: str = ""


SYSTEM = (
    "Extract ticket details. Respond ONLY with valid JSON. No explanation.\n"
    'Schema: {"customer_name": string, "product": string, '
    '"issue_type": "Billing" | "Technical" | "Account" | "Other", '
    '"urgency": integer from 1 (low) to 5 (critical), "summary": string (one sentence)}'
)


def call_llm(messages):
    resp = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=250,
        response_format={"type": "json_object"}, messages=messages)
    return resp.choices[0].message.content


def short_error(e):
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'json'}: {x['msg']}"
                     for x in e.errors())


def extract_ticket(text, max_attempts=3, fake_replies=None):
    """fake_replies: optional list of canned replies used for the first attempts (demo only)."""
    fake = list(fake_replies or [])
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": text}]
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        try:
            raw = fake.pop(0) if fake else call_llm(messages)
        except Exception as e:
            last_error = f"API error: {type(e).__name__}"
            print(f"Attempt {attempt}: {last_error}")
            continue
        try:
            info = TicketInfo.model_validate_json(raw)
            print(f"Attempt {attempt}: success")
            return Result(True, info, attempt)
        except ValidationError as e:
            last_error = short_error(e)
            print(f"Attempt {attempt}: validation error ({last_error})")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             f"Your JSON failed validation:\n{e}\n"
                             "Fix the problems and return ONLY the corrected JSON."})
    return Result(False, None, max_attempts, last_error)


def show(result):
    if result.success:
        print(result.ticket)
    else:
        print(f"FAILED after {result.attempts} attempts. Last error: {result.error}")
    print()


TICKETS = [
    "Hi, I'm Anita Sharma. The mobile app keeps crashing every time I open my invoices. Our month-end close is tomorrow, please help urgently!",
    "This is Ravi from Sri Traders. I was charged twice for the Pro subscription this month. Not urgent, but please refund.",
    "Hello, Meena here. I can't log in to the dashboard, it says my account is locked. I have a client demo in one hour!!",
    "Karthik: could you change the email address on my Basic plan account to karthik.new@example.com? No rush.",
    "Priya Nair, using the reporting module. The export to CSV button does nothing. It's annoying but I can work around it.",
]

if __name__ == "__main__":
    print("=== 5 real tickets ===")
    for i, t in enumerate(TICKETS, 1):
        print(f"--- Ticket {i} ---")
        show(extract_ticket(t))

    print("=== Retry demo (first reply simulated with urgency 9) ===")
    bad = ('{"customer_name": "Anita Sharma", "product": "Mobile app", '
           '"issue_type": "Technical", "urgency": 9, "summary": "App crashes on invoices."}')
    show(extract_ticket(TICKETS[0], fake_replies=[bad]))

    print("=== Clean failure demo (3 simulated bad replies) ===")
    show(extract_ticket(TICKETS[0], fake_replies=[bad, bad, bad]))