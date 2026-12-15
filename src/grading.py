"""
LLM grading for one retrieved evidence group.
"""

import json
import logging
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.grading_config import MAX_RETRIES, MAX_GRADING_CHUNKS
from src.messages import (
    NOT_FOUND_MESSAGE,
    RETRIEVAL_NOT_FOUND_MESSAGE,
    GRADER_ERROR_MESSAGE,
)

load_dotenv()

logger = logging.getLogger(__name__)

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

MODEL = "gemini-3.5-flash-lite"


GROUP_GRADING_PROMPT = """
You are the evidence grader for a version-aware developer documentation
assistant.

You are given ONE complete reranked retrieval result set for ONE user
question.

You must judge the evidence as a GROUP, not as independent retrieval
decisions.

User question:
{question}

Expected API version:
{expected_version}

Expected document type:
{expected_doc_type}

Search query used for this retrieval attempt:
{search_query}

Retrieved candidates, in RRF/reranked order:
{candidates}

For every candidate evaluate:

1. relevant
   Does the chunk contain information that helps answer the question?

2. version_correct
   Does the chunk match the expected API version?

3. doc_type_correct
   Is the chunk an appropriate document type for this question?

Then evaluate the COMPLETE SET together.

Determine:

4. evidence_sufficient
   Is the selected evidence collectively sufficient to answer the user's
   question without guessing or using outside knowledge?

5. selected_candidate_ids
   Which candidates should be passed to generation?

6. rewritten_question
   If the evidence is insufficient, provide ONE better search query for
   the next retrieval attempt.

Return ONLY valid JSON:

{{
  "evidence_sufficient": true,
  "selected_candidate_ids": [0, 2],
  "results": [
    {{
      "candidate_id": 0,
      "relevant": true,
      "version_correct": true,
      "doc_type_correct": true
    }}
  ],
  "rewritten_question": null,
  "reason": "short explanation"
}}

Rules:

- Include one result for every candidate.
- Never select a candidate unless all three candidate checks are true.
- selected_candidate_ids may contain only valid candidate IDs.
- evidence_sufficient is a GROUP decision.
- Do NOT require every candidate to be relevant.
- Some retrieved chunks may be irrelevant while the overall evidence is
  still sufficient.
- The selected chunks must collectively contain enough information to answer
  the question.
- Do not invent versions, endpoints, behavior, or facts.
- If evidence is insufficient, rewritten_question must target the missing
  information.
- If evidence is sufficient, rewritten_question must be null.
"""


def _format_candidates(
    question,
    expected_version,
    expected_doc_type,
    chunks,
):
    candidates = []

    for candidate_id, chunk in enumerate(chunks):
        candidates.append(
            {
                "candidate_id": candidate_id,
                "chunk_id": chunk.get("chunk_id"),
                "question": question,
                "expected_version": expected_version,
                "expected_doc_type": expected_doc_type,
                "chunk_metadata": {
                    key: value
                    for key, value in chunk.items()
                    if key != "text"
                },
                "chunk_text": chunk.get("text", ""),
            }
        )

    return candidates


def _parse_grade_response(
    response_text,
    candidate_count,
):
    result = json.loads(
        response_text.strip()
    )

    raw_results = result.get(
        "results",
        [],
    )

    results = {}

    for item in raw_results:
        candidate_id = item.get("candidate_id")

        if not isinstance(candidate_id, int):
            continue

        if not (0 <= candidate_id < candidate_count):
            continue

        results[candidate_id] = {
            "relevant": bool(item.get("relevant", False)),
            "version_correct": bool(item.get("version_correct", False)),
            "doc_type_correct": bool(item.get("doc_type_correct", False)),
        }

    selected_ids = []

    for candidate_id in result.get("selected_candidate_ids", []):
        if not isinstance(candidate_id, int):
            continue

        if not (0 <= candidate_id < candidate_count):
            continue

        checks = results.get(candidate_id, {})

        if (
            checks.get("relevant", False)
            and checks.get("version_correct", False)
            and checks.get("doc_type_correct", False)
        ):
            selected_ids.append(candidate_id)

    evidence_sufficient = bool(
        result.get("evidence_sufficient", False)
    )

    if not selected_ids:
        evidence_sufficient = False

    rewritten_question = result.get("rewritten_question")

    if (
        not isinstance(rewritten_question, str)
        or not rewritten_question.strip()
    ):
        rewritten_question = None

    return {
        "evidence_sufficient": evidence_sufficient,
        "selected_candidate_ids": selected_ids,
        "results": results,
        "rewritten_question": rewritten_question,
        "reason": str(result.get("reason", "")).strip(),
    }


def _grade_group(
    question,
    expected_version,
    expected_doc_type,
    search_query,
    chunks,
):
    if not chunks:
        return {
            "status": "no_candidates",
            "evidence_sufficient": False,
            "selected_candidate_ids": [],
            "selected_chunks": [],
            "rewritten_question": None,
            "reason": "Retrieval returned no candidates.",
        }

    candidates = _format_candidates(
        question,
        expected_version,
        expected_doc_type,
        chunks,
    )

    prompt = GROUP_GRADING_PROMPT.format(
        question=question,
        expected_version=expected_version,
        expected_doc_type=expected_doc_type,
        search_query=search_query,
        candidates=json.dumps(
            candidates,
            ensure_ascii=False,
        ),
    )

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )

        parsed = _parse_grade_response(
            response.text,
            len(chunks),
        )

    except (
        json.JSONDecodeError,
        AttributeError,
        TypeError,
        KeyError,
        ValueError,
    ) as exc:
        logger.exception("Grader response validation failed: %s", exc)
        return {
            "status": "grader_error",
            "error_type": "invalid_grader_response",
            "evidence_sufficient": False,
            "selected_candidate_ids": [],
            "selected_chunks": [],
            "rewritten_question": None,
            "reason": "Grader response could not be validated.",
        }

    except Exception as exc:
        logger.exception("Grader service call failed: %s", exc)
        return {
            "status": "grader_error",
            "error_type": "grader_service_error",
            "evidence_sufficient": False,
            "selected_candidate_ids": [],
            "selected_chunks": [],
            "rewritten_question": None,
            "reason": "The grading service failed.",
        }

    selected_chunks = [
        chunks[candidate_id]
        for candidate_id in parsed["selected_candidate_ids"]
    ]

    return {
        "status": (
            "found"
            if parsed["evidence_sufficient"]
            else "insufficient"
        ),
        **parsed,
        "selected_chunks": selected_chunks,
    }


def retrieve_and_grade(
    question,
    expected_version,
    expected_doc_type,
    retrieve_fn,
    on_attempt=None,
):
    original_question = question
    search_query = question

    for attempt in range(
        1,
        MAX_RETRIES + 2,
    ):
        retrieved = retrieve_fn(
            search_query,
            expected_version=expected_version,
        )

        if isinstance(retrieved, dict):
            chunks = retrieved.get("chunks", [])
        else:
            chunks = retrieved

        if not isinstance(chunks, list):
            chunks = []

        chunks = chunks[:MAX_GRADING_CHUNKS]

        if on_attempt:
            on_attempt(
                {
                    "attempt": attempt,
                    "search_query": search_query,
                    "retrieved_chunks": chunks,
                }
            )

        if not chunks:
            if attempt == MAX_RETRIES + 1:
                return {
                    "status": "not_found",
                    "evidence_sufficient": False,
                    "message": RETRIEVAL_NOT_FOUND_MESSAGE,
                    "attempts": attempt,
                    "original_question": original_question,
                    "search_query": search_query,
                }
            continue

        grading = _grade_group(
            question=original_question,
            expected_version=expected_version,
            expected_doc_type=expected_doc_type,
            search_query=search_query,
            chunks=chunks,
        )

        if grading["status"] == "found":
            return {
                "status": "found",
                "evidence_sufficient": True,
                "message": "Evidence found.",
                "attempts": attempt,
                "original_question": original_question,
                "search_query": search_query,
                "chunks": grading.get("selected_chunks", []),
                "selected_candidate_ids": grading.get("selected_candidate_ids", []),
                "grading_reason": grading.get("reason", ""),
            }

        if grading["status"] == "grader_error":
            if attempt == MAX_RETRIES + 1:
                return {
                    "status": "grading_error",
                    "evidence_sufficient": False,
                    "message": GRADER_ERROR_MESSAGE,
                    "attempts": attempt,
                    "original_question": original_question,
                    "search_query": search_query,
                    "error_type": grading.get("error_type", "grader_error"),
                }
            continue

        rewritten_question = grading.get("rewritten_question")

        if rewritten_question:
            search_query = rewritten_question

        if attempt == MAX_RETRIES + 1:
            return {
                "status": "not_found",
                "evidence_sufficient": False,
                "message": NOT_FOUND_MESSAGE,
                "attempts": attempt,
                "original_question": original_question,
                "search_query": search_query,
                "grading_reason": grading.get("reason", ""),
            }

    return {
        "status": "not_found",
        "evidence_sufficient": False,
        "message": NOT_FOUND_MESSAGE,
        "attempts": MAX_RETRIES + 1,
        "original_question": original_question,
        "search_query": search_query,
    }


def _format_legacy_candidates(groups):
    candidates = []
    candidate_id = 0

    for group in groups:
        for chunk in group["chunks"]:
            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "question": group["question"],
                    "expected_version": group["expected_version"],
                    "expected_doc_type": group["expected_doc_type"],
                    "chunk_metadata": {
                        key: value
                        for key, value in chunk.items()
                        if key != "text"
                    },
                    "chunk_text": chunk["text"],
                }
            )
            candidate_id += 1

    return candidates


def _grade_batch(groups):
    candidates = _format_legacy_candidates(groups)

    if not candidates:
        return {}, {}

    prompt = """
You are grading retrieved document chunks.

Candidates:
{candidates}

Return ONLY valid JSON:

{{
  "results": [
    {{
      "candidate_id": 0,
      "relevant": true,
      "version_correct": true,
      "doc_type_correct": true
    }}
  ],
  "rewritten_questions": []
}}

A candidate passes only if all three checks are true.
""".format(
        candidates=json.dumps(
            candidates,
            ensure_ascii=False,
        )
    )

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )

        result = json.loads(response.text.strip())

        grades = {
            item["candidate_id"]: (
                item.get("relevant", False)
                and item.get("version_correct", False)
                and item.get("doc_type_correct", False)
            )
            for item in result.get("results", [])
        }

        rewrites = {
            item["candidate_id"]: item["question"]
            for item in result.get("rewritten_questions", [])
            if item.get("question")
        }

        return grades, rewrites

    except (
        json.JSONDecodeError,
        AttributeError,
        TypeError,
        KeyError,
        ValueError,
    ) as exc:
        logger.exception("Legacy batch grading failed: %s", exc)
        return {}, {}


def _retrieve_groups(
    groups,
    retrieve_fn,
):
    retrieved = []

    for group in groups:
        result = retrieve_fn(
            group["question"],
            expected_version=group["expected_version"],
        )

        if isinstance(result, dict):
            chunks = result.get("chunks", [])
        else:
            chunks = result

        if not isinstance(chunks, list):
            chunks = []

        retrieved.append(
            {
                **group,
                "chunks": chunks[:MAX_GRADING_CHUNKS],
            }
        )

    return retrieved


def retrieve_and_grade_batch(
    groups,
    retrieve_fn,
):
    current_groups = [dict(group) for group in groups]

    for attempt in range(MAX_RETRIES + 1):
        current_groups = _retrieve_groups(
            current_groups,
            retrieve_fn,
        )

        grades, rewrites = _grade_batch(current_groups)

        passed_groups = []
        candidate_id = 0
        rewrite_by_group = {}

        for group_index, group in enumerate(current_groups):
            passed_chunks = []

            for chunk in group["chunks"]:
                if grades.get(candidate_id, False):
                    passed_chunks.append(chunk)

                if candidate_id in rewrites:
                    rewrite_by_group[group_index] = rewrites[candidate_id]

                candidate_id += 1

            if passed_chunks:
                passed_groups.append(
                    {
                        **group,
                        "chunks": passed_chunks,
                    }
                )

        if len(passed_groups) == len(current_groups) and current_groups:
            return {
                "status": "found",
                "evidence_sufficient": True,
                "groups": passed_groups,
            }

        if attempt >= MAX_RETRIES:
            break

        current_groups = [
            {
                **group,
                "question": rewrite_by_group.get(i, group["question"]),
            }
            for i, group in enumerate(current_groups)
        ]

    return {
        "status": "not_found",
        "evidence_sufficient": False,
        "message": NOT_FOUND_MESSAGE,
    }