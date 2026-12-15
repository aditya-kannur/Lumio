from contextlib import asynccontextmanager
import traceback

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import src.constants as constants
from src.graph import build_graph
from src.retrieval_pipeline import (
    load_all_chunks,
    build_chroma_collection,
    build_bm25_index,
)


class AskRequest(BaseModel):
    question: str
    session_id: str = "default"


_pipeline = {}

# In-memory conversation history.
# Each session has its own conversation.
_conversation_history = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = load_all_chunks()

    # Keep REFERENCE_AVAILABLE_VERSIONS synced with actual indexed reference chunks
    indexed_ref_versions = sorted(
        {
            chunk.get("version")
            for chunk in chunks
            if chunk.get("doc_type") == "reference" and chunk.get("version")
        }
    )
    if indexed_ref_versions:
        constants.REFERENCE_AVAILABLE_VERSIONS[:] = indexed_ref_versions

    collection = build_chroma_collection(chunks)
    bm25 = build_bm25_index(chunks)

    graph = build_graph(
        collection=collection,
        bm25=bm25,
        chunks=chunks,
    )

    _pipeline["graph"] = graph
    _pipeline["chunks"] = chunks
    _pipeline["collection"] = collection
    _pipeline["bm25"] = bm25

    yield


app = FastAPI(lifespan=lifespan)


@app.post("/ask")
def ask(req: AskRequest):
    try:
        session_id = req.session_id

        history = _conversation_history.setdefault(
            session_id,
            [],
        )

        state = {
            "question": req.question,
            "status": "pending",
            "history": history.copy(),
        }

        result = _pipeline["graph"].invoke(state)

        # Store only compact fields so raw retrieved chunks do not bloat prompts
        history.append({
            "question": req.question,
            "understood": result.get("understood"),
            "answer": result.get("answer") or result.get("message"),
            "status": result.get("status"),
        })

        # Keep only the latest 10 exchanges.
        if len(history) > 10:
            del history[:-10]

        status = result.get("status")

        if status == "needs_clarification":
            return {
                "type": "clarification",
                "message": result.get("message"),
            }

        if status == "not_found":
            return {
                "type": "not_found",
                "message": result.get("message"),
            }

        if status in {
            "understanding_error",
            "routing_error",
            "retrieval_error",
            "grading_error",
            "generation_error",
            "verification_error",
            "verification_failed",
            "verification_failed_final",
            "hallucination_flagged",
            "unsupported_graph_flow",
        }:
            return {
                "type": "error",
                "message": result.get(
                    "message",
                    "The request could not be completed safely.",
                ),
            }

        return {
            "type": "answer",
            "answer": result.get("answer"),
            "citations": result.get("citations", []),
        }

    except Exception:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "type": "error",
                "message": (
                    "The request could not be completed. "
                    "Please try again."
                ),
            },
        )