import os

import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

load_dotenv()
client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"), timeout=60)
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
IDK = "I don't know."
MIN_SCORE = 0.25      # cosine similarity; lower = more answers, higher = more refusals

_db = chromadb.PersistentClient(path="chroma_db")
col = _db.get_or_create_collection("manual", metadata={"hnsw:space": "cosine"})


def load_prompt(name, **variables):
    with open(f"prompts/{name}.txt", encoding="utf-8") as f:
        text = f.read()
    for key, value in variables.items():       # pass retrieved context last
        text = text.replace("{" + key + "}", str(value))
    return text


def embed(texts):
    out = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 64])
        out.extend(d.embedding for d in resp.data)
    return out


def ingest(pdf="manual.pdf"):
    if col.count() > 0:
        return col.count()
    pages = PyPDFLoader(pdf).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50).split_documents(pages)
    texts = [c.page_content for c in chunks]
    col.add(ids=[f"c{i}" for i in range(len(chunks))], documents=texts,
            embeddings=embed(texts),
            metadatas=[{"page": c.metadata.get("page", 0) + 1} for c in chunks])
    return len(chunks)


def retrieve(query, k=3):
    res = col.query(query_embeddings=embed([query]), n_results=k)
    return [{"text": res["documents"][0][i], "page": res["metadatas"][0][i]["page"],
             "score": round(1 - res["distances"][0][i], 3)}
            for i in range(len(res["documents"][0]))]


def complete(prompt, max_tokens=250):
    resp = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content.strip()


def is_refusal(answer):
    return "i don't know" in answer.lower().replace("\u2019", "'")


def answer_question(question):
    """Returns (answer, pages, retrieved_chunks)."""
    chunks = retrieve(question, k=3)
    relevant = [c for c in chunks if c["score"] >= MIN_SCORE]
    if not relevant:
        return IDK, [], chunks
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in relevant)
    answer = complete(load_prompt("rag_answer", question=question, context=context))
    pages = [] if is_refusal(answer) else sorted({c["page"] for c in relevant})
    return answer, pages, chunks