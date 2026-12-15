import difflib
import json
import logging
import os
import re
import time

from dotenv import load_dotenv
from google import genai

from src.constants import KNOWN_VERSIONS
from src.prompts.system_prompt import SYSTEM_PROMPT

load_dotenv()

logger = logging.getLogger(__name__)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


def _normalize_version_string(raw_version):
    """
    Normalize minor date typos (e.g., '021-05-13' -> '2021-05-13') when a
    1-character edit uniquely matches a known Notion API version.
    Explicit unknown versions like '2030-01-01' remain untouched.
    """
    if not raw_version or not isinstance(raw_version, str):
        return raw_version

    cleaned = raw_version.strip().rstrip(".")
    if cleaned in KNOWN_VERSIONS:
        return cleaned

    if re.fullmatch(r"\d{3}-\d{2}-\d{2}", cleaned):
        candidate = f"2{cleaned}"
        if candidate in KNOWN_VERSIONS:
            return candidate

    matches = difflib.get_close_matches(
        cleaned,
        KNOWN_VERSIONS,
        n=1,
        cutoff=0.88,
    )
    if matches:
        return matches[0]

    return cleaned


def _call_gemini_with_retry(prompt: str, max_attempts: int = 2) -> str:
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                },
            )
            return response.text
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Query understanding Gemini call failed (attempt %d/%d): %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                time.sleep(0.5 * attempt)
    raise last_exc


def understand_query(question: str, history=None):
    """
    Understand the current question using previous conversation context.
    """
    history = history or []
    history_text = ""

    if history:
        history_text = "\n\nPrevious conversation:\n"

        for item in history[-5:]:
            previous_question = item.get("question", "")
            if "understood" in item or "answer" in item:
                compact_prev = {
                    "understood": item.get("understood"),
                    "answer": item.get("answer"),
                    "status": item.get("status"),
                }
            else:
                prev_resp = item.get("response", {})
                compact_prev = {
                    k: v
                    for k, v in prev_resp.items()
                    if k not in {"chunks", "graded_result", "generation_result"}
                }

            history_text += (
                f"User: {previous_question}\n"
                f"Assistant: {json.dumps(compact_prev)}\n"
            )

        history_text += (
            "\nUse this previous conversation only to resolve "
            "references, missing versions, or follow-up questions. "
            "The current question takes priority.\n"
        )

    prompt = f"""
{SYSTEM_PROMPT}

Known versions:
{json.dumps(KNOWN_VERSIONS)}

{history_text}

Current user question:
{question}

Interpret the current question in the context of the previous conversation.

INTENT CLASSIFICATION RULES:
- "reference": Asking how to use a specific API endpoint, parameter, request/response schema, or behavior in ONE version (e.g., "How do I create a page in 2025-09-03?").
- "diagnostic": Asking what changed, what is new, why something behaves differently, or asking for a summary/overview of ONE API version (e.g., "What changed in version 2022-06-28?", "Give me a summary of version 2021-05-13").
- "migration": Asking how to upgrade, migrate, or move between TWO versions ("from_version" and "to_version").

IMPORTANT VERSION RULES:
1. If the user explicitly mentions a version string such as
   "2030-01-01", ALWAYS return that exact version string.
   Do NOT replace it with null just because it is not in Known versions.
2. If the user has an obvious 1-digit typo in a known date such as "021-05-13",
   normalize it to the matching known version ("2021-05-13").
3. For reference or diagnostic questions:
   return the explicitly mentioned version in the "version" field.
4. For migration questions:
   return explicitly mentioned versions in "from_version"
   and "to_version", even if either version is unknown.
5. Only return null when the user genuinely did not provide
   that version.
6. If the current question is a follow-up containing only a version,
   such as "2022-06-28", use the previous conversation to determine
   what the user is asking about.

Return JSON only:
{{
  "intent": "reference" | "diagnostic" | "migration",
  "version": "YYYY-MM-DD or null",
  "from_version": "YYYY-MM-DD or null",
  "to_version": "YYYY-MM-DD or null"
}}
"""

    raw_text = _call_gemini_with_retry(prompt)

    try:
        result = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"Invalid JSON returned by query understanding: {raw_text}"
        ) from exc

    if "version" in result and result["version"] is not None:
        result["version"] = _normalize_version_string(result["version"])
    if "from_version" in result and result["from_version"] is not None:
        result["from_version"] = _normalize_version_string(result["from_version"])
    if "to_version" in result and result["to_version"] is not None:
        result["to_version"] = _normalize_version_string(result["to_version"])

    return result