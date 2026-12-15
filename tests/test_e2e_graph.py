import json
from types import SimpleNamespace
from unittest.mock import patch

import src.generation as gen_mod
import src.grading as grade_mod
import src.query_understanding as qu_mod
import src.verification as ver_mod
from src.graph import build_graph


def _fake_chunk(chunk_id="28c393af96f023fd", version="2025-09-03", doc_type="reference"):
    return {
        "chunk_id": chunk_id,
        "doc_type": doc_type,
        "endpoint": "/v1/pages",
        "method": "post",
        "version": version,
        "text": "POST /v1/pages — Create a page.",
    }


def test_e2e_compiled_graph_reference_happy_path():
    chunk = _fake_chunk()
    graph = build_graph(collection=None, bm25=None, chunks=[chunk])

    with (
        patch.object(
            qu_mod.client.models,
            "generate_content",
            return_value=SimpleNamespace(
                text=json.dumps(
                    {
                        "intent": "reference",
                        "version": "2025-09-03",
                        "from_version": None,
                        "to_version": None,
                    }
                )
            ),
        ),
        patch(
            "src.graph.hybrid_retrieve",
            return_value=[chunk],
        ),
        patch.object(
            grade_mod.client.models,
            "generate_content",
            return_value=SimpleNamespace(
                text=json.dumps(
                    {
                        "evidence_sufficient": True,
                        "selected_candidate_ids": [0],
                        "results": [
                            {
                                "candidate_id": 0,
                                "relevant": True,
                                "version_correct": True,
                                "doc_type_correct": True,
                            }
                        ],
                        "rewritten_question": None,
                        "reason": "Exact match.",
                    }
                )
            ),
        ),
        patch.object(
            gen_mod.client.models,
            "generate_content",
            return_value=SimpleNamespace(
                text=json.dumps(
                    {
                        "answer": "Send a POST request to /v1/pages.",
                        "used_chunk_ids": ["28c393af96f023fd"],
                    }
                )
            ),
        ),
        patch.object(
            ver_mod.client.models,
            "generate_content",
            return_value=SimpleNamespace(
                text=json.dumps(
                    {
                        "verified": True,
                        "supported": True,
                        "version_mixed": False,
                        "irrelevant_evidence": False,
                        "citation_supported": True,
                        "hallucination": False,
                        "failure_type": "none",
                        "confidence": 0.98,
                        "reason": "Supported by chunk.",
                    }
                )
            ),
        ),
    ):
        result = graph.invoke(
            {
                "question": "How do I create a page in version 2025-09-03?",
                "history": [],
            }
        )

    assert result["status"] == "ok"
    assert result["answer"] == "Send a POST request to /v1/pages."
    assert result["citations"] == [
        "[Source: reference | /v1/pages | version 2025-09-03]"
    ]


def test_version_typo_normalization():
    assert qu_mod._normalize_version_string("021-05-13") == "2021-05-13"
    assert qu_mod._normalize_version_string("2026-03-11.") == "2026-03-11"
    assert qu_mod._normalize_version_string("2030-01-01") == "2030-01-01"