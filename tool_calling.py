import json
import os
import sqlite3

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"), timeout=30)
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")
DB = "orders.db"

# ---------- Data ----------
CUSTOMERS = {
    1: {"id": 1, "name": "Arun", "plan": "Basic", "city": "Chennai"},
    2: {"id": 2, "name": "Priya", "plan": "Premium", "city": "Bengaluru"},
    3: {"id": 3, "name": "Rahul", "plan": "Standard", "city": "Pune"},
}


def setup_db():
    with sqlite3.connect(DB) as c:
        c.execute("DROP TABLE IF EXISTS orders")
        c.execute("""CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY, customer_id INTEGER,
            status TEXT, item TEXT, eta TEXT)""")
        c.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", [
            (1040, 1, "Delivered", "Keyboard", "2026-03-05"),
            (1041, 3, "Processing", "Headphones", "2026-03-15"),
            (1042, 2, "Out for delivery", "Laptop bag", "2026-03-12"),
            (1043, 2, "Shipped", "USB-C cable", "2026-03-14"),
        ])


# ---------- Tools (always return a dict) ----------
def get_customer(customer_id):
    try:
        cid = int(customer_id)
    except (TypeError, ValueError):
        return {"error": f"'{customer_id}' is not a valid customer id."}
    return CUSTOMERS.get(cid) or {"error": f"Customer {cid} was not found."}


def get_order_status(order_id):
    try:
        oid = int(order_id)
    except (TypeError, ValueError):
        return {"error": f"'{order_id}' is not a valid order id."}
    try:
        with sqlite3.connect(DB) as c:
            c.row_factory = sqlite3.Row
            row = c.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
    except sqlite3.Error:
        return {"error": "The order database is unavailable."}
    return dict(row) if row else {"error": f"Order {oid} was not found."}


FUNCTIONS = {"get_customer": get_customer, "get_order_status": get_order_status}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_customer",
        "description": "Get a customer's name, plan and city by customer id.",
        "parameters": {"type": "object",
                       "properties": {"customer_id": {"type": "integer"}},
                       "required": ["customer_id"]}}},
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Get the status, item and delivery date of an order by order id.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "integer"}},
                       "required": ["order_id"]}}},
]


def execute(name, raw_args):
    """Never raises: unknown tools and bad arguments become error dicts."""
    func = FUNCTIONS.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'. Available tools: {list(FUNCTIONS)}"}
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return {"error": "The tool arguments were not valid JSON."}
    try:
        return func(**args)
    except TypeError as e:
        return {"error": f"Bad arguments for '{name}': {e}"}


def ask(question, max_rounds=4):
    print(f"\n=== User: {question}")
    messages = [
        {"role": "system", "content":
            "You are a support assistant. Use the tools to look up customers and orders. "
            "Answer in one or two short sentences using only tool results. "
            "If a tool returns an error, tell the user clearly and do not guess."},
        {"role": "user", "content": question},
    ]
    for _ in range(max_rounds):
        msg = client.chat.completions.create(
            model=MODEL, temperature=0, messages=messages,
            tools=TOOLS, tool_choice="auto").choices[0].message
        if not msg.tool_calls:
            print(f"Answer: {msg.content}")
            return
        messages.append(msg)
        calls = []
        for call in msg.tool_calls:
            result = execute(call.function.name, call.function.arguments)
            calls.append(f"Tool: {call.function.name}({call.function.arguments})")
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})
        print(" | ".join(calls))
    print("Stopped: too many tool rounds.")


if __name__ == "__main__":
    setup_db()
    ask("Which plan is customer 2 on and where is order 1042?")   # two tool calls
    ask("Which plan is customer 99 on?")                          # unknown customer id
    ask("Where is order 9999?")                                   # unknown order id

    # A tool name the model never normally invents, so test the handler directly
    print("\n=== Invented tool name (tested directly)")
    print("Tool: cancel_order({\"order_id\": 1042})")
    print("Result:", execute("cancel_order", '{"order_id": 1042}'))