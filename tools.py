import json

from rag import retrieve

CUSTOMERS = {
    1: {"id": 1, "name": "Arun", "plan": "Basic", "city": "Chennai"},
    2: {"id": 2, "name": "Priya", "plan": "Premium", "city": "Bengaluru"},
    3: {"id": 3, "name": "Rahul", "plan": "Standard", "city": "Pune"},
}
ORDERS = {
    1042: {"order_id": 1042, "status": "Out for delivery", "item": "Laptop bag", "eta": "2026-03-12"},
    1043: {"order_id": 1043, "status": "Shipped", "item": "USB-C cable", "eta": "2026-03-14"},
}


def get_customer(customer_id):
    return CUSTOMERS.get(int(customer_id)) or {"error": f"Customer {customer_id} was not found."}


def get_order_status(order_id):
    return ORDERS.get(int(order_id)) or {"error": f"Order {order_id} was not found."}


def search_manual(query):
    chunks = [c for c in retrieve(query, k=3) if c["score"] >= 0.25]
    if not chunks:
        return {"error": "Nothing relevant found in the manual."}
    return {"passages": [{"page": c["page"], "text": c["text"]} for c in chunks]}


FUNCTIONS = {"get_customer": get_customer, "get_order_status": get_order_status,
             "search_manual": search_manual}


def _tool(name, desc, prop, typ):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": {prop: {"type": typ}},
                       "required": [prop]}}}


TOOLS = [
    _tool("get_customer", "Get a customer's name, plan and city by customer id.", "customer_id", "integer"),
    _tool("get_order_status", "Get status, item and delivery date of an order by order id.", "order_id", "integer"),
    _tool("search_manual", "Search the product manual for how-to, features, setup or troubleshooting information.", "query", "string"),
]


def execute(name, raw_args):
    """Never raises: unknown tools and bad arguments become error dicts."""
    func = FUNCTIONS.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'. Available tools: {list(FUNCTIONS)}"}
    try:
        return func(**json.loads(raw_args or "{}"))
    except (TypeError, ValueError):
        return {"error": f"Bad arguments for '{name}'."}