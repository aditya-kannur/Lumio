from src.router import route_query
from src.messages import CLARIFICATION_QUESTION


def test_reference_routes_to_reference_with_version():
    r = route_query({"intent": "reference", "version": "2025-09-03"})
    assert r == {"status": "ready", "doc_types": ["reference"], "version": "2025-09-03"}


def test_diagnostic_routes_to_changelog_and_reference():
    r = route_query({"intent": "diagnostic", "version": "2022-06-28"})
    assert r["status"] == "ready"
    assert r["doc_types"] == ["changelog", "reference"]


def test_migration_requires_both_versions():
    r = route_query({"intent": "migration", "from_version": "2021-08-16", "to_version": None})
    assert r == {
        "status": "needs_clarification",
        "message": "What Notion API version are you migrating to?",
    }


def test_reference_without_version_does_not_guess_latest():
    r = route_query({"intent": "reference", "version": None})
    assert r["status"] == "needs_clarification"
    assert r["message"] == CLARIFICATION_QUESTION


def test_unknown_intent_is_not_found():
    r = route_query({"intent": "other", "version": "2022-06-28"})
    assert r == {
        "status": "not_found",
        "message": (
            "I could not determine a supported request type from your question. "
            "Supported request types are reference, diagnostic, and migration."
        ),
    }