import json
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import rag
import tools

app = FastAPI(title="RAG Assistant API")


@app.on_event("startup")
def startup():
    print(f"Chunks in Chroma: {rag.ingest()}")


class Source(BaseModel):
    page: Optional[int] = None
    file: Optional[str] = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


class ClassifyRequest(BaseModel):
    ticket: str = Field(min_length=1, max_length=2000)


class ClassifyResponse(BaseModel):
    category: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    tools_used: List[str]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        answer, pages, _ = rag.answer_question(req.question)
    except Exception:
        raise HTTPException(502, "The model or embedding service failed.")
    return AskResponse(answer=answer, sources=[Source(page=p) for p in pages])


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    try:
        out = rag.complete(rag.load_prompt("classifier_v2", ticket=req.ticket), max_tokens=10)
    except Exception:
        raise HTTPException(502, "The model service failed.")
    found = [c for c in ("Billing", "Technical", "Account") if c.lower() in out.lower()]
    return ClassifyResponse(category=found[0] if len(found) == 1 else "Unknown")


SYSTEM = (
    "You are a support assistant. You have three tools: get_customer, get_order_status, "
    "and search_manual (the product manual). Pick the tool that fits the question; use no tool "
    "for small talk. For manual questions answer ONLY from search_manual results; if they do "
    "not contain the answer, say: I don't know. If a tool returns an error, say so clearly. "
    "Answer in one to three short sentences."
)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": req.message}]
    used, pages = [], set()
    try:
        for _ in range(4):
            msg = rag.client.chat.completions.create(
                model=rag.MODEL, temperature=0, max_tokens=300, messages=messages,
                tools=tools.TOOLS, tool_choice="auto").choices[0].message
            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                srcs = [Source(page=p) for p in sorted(pages)]
                if rag.is_refusal(answer):
                    srcs = []
                return ChatResponse(answer=answer, sources=srcs, tools_used=used)
            messages.append(msg)
            for call in msg.tool_calls:
                name, raw = call.function.name, call.function.arguments
                used.append(f"{name}({raw})")
                print(f"Tool: {name}({raw})")
                result = tools.execute(name, raw)
                for p in result.get("passages", []):
                    pages.add(p["page"])
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result)})
    except Exception:
        raise HTTPException(502, "The model service failed.")
    return ChatResponse(answer="Sorry, I could not finish that.", sources=[], tools_used=used)