import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import chat, get_collection

app = FastAPI(title="Tesla Filing Room API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

histories: dict[str, list[Any]] = {}


class ChatRequest(BaseModel):
    question: str
    session_id: str = "local-session"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict[str, Any]:
    collection = get_collection()
    total = collection.count()
    metadata = collection.get(limit=total, include=["metadatas"])["metadatas"]
    pages = {item.get("page", 0) for item in metadata}
    sections = sorted({item.get("section", "Unknown") for item in metadata})
    return {"total_chunks": total, "total_pages_indexed": len(pages), "sections": sections}


@app.post("/chat")
def run_chat(request: ChatRequest) -> dict[str, str]:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        answer, histories[request.session_id] = chat(request.question, histories.get(request.session_id, []))
        return {"answer": answer}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error