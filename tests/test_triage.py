from src.classifier import CircuitBreaker
from src.router import check_input_quality, route_ticket
from src.schemas import ModelPrediction, Ticket


def make_ticket(**overrides) -> Ticket:
    defaults = {
        "id": "T-9999",
        "received_at": "2026-11-16 10:00",
        "customer": "Alex Rivera",
        "subject": "Invoice question",
        "body": "Could you please send me a PDF copy of my last invoice?",
    }
    defaults.update(overrides)
    return Ticket(**defaults)


def make_prediction(**overrides) -> ModelPrediction:
    defaults = {
        "category": "Billing",
        "priority": "Low",
        "category_confidence": 0.92,
        "priority_confidence": 0.90,
        "rationale": "Routine invoice copy request.",
    }
    defaults.update(overrides)
    return ModelPrediction(**defaults)


def test_missing_body_escalates():
    ticket = make_ticket(body="")
    assert check_input_quality(ticket) == "missing_body"


def test_insufficient_text_escalates():
    ticket = make_ticket(subject="Hi", body="help")
    assert check_input_quality(ticket) == "insufficient_text"


def test_high_confidence_auto_triages():
    decision = route_ticket(make_ticket(), make_prediction())
    assert decision.needs_review == "no"
    assert decision.category == "Billing"
    assert decision.priority == "Low"


def test_low_category_confidence_escalates():
    pred = make_prediction(category_confidence=0.60)
    decision = route_ticket(make_ticket(), pred)
    assert decision.needs_review == "yes"
    assert decision.category is None
    assert "low_category_confidence" in (decision.review_reason or "")


def test_urgent_requires_higher_confidence():
    pred = make_prediction(priority="Urgent", priority_confidence=0.80)
    decision = route_ticket(make_ticket(), pred)
    assert decision.needs_review == "yes"
    assert "low_priority_confidence" in (decision.review_reason or "")


def test_high_risk_keyword_conflict_escalates():
    ticket = make_ticket(
        subject="Device overheating",
        body="My hub is smoking and feels like a fire hazard.",
    )
    pred = make_prediction(category="Technical", priority="Low")
    decision = route_ticket(ticket, pred)
    assert decision.needs_review == "yes"
    assert "high_risk_keyword_conflict" in (decision.review_reason or "")


def test_api_failure_routes_safely_to_human():
    decision = route_ticket(make_ticket(), prediction=None, error_reason="api_timeout")
    assert decision.needs_review == "yes"
    assert decision.category is None
    assert decision.priority is None
    assert decision.review_reason == "api_timeout"


def test_circuit_breaker_opens_after_threshold():
    cb = CircuitBreaker(threshold=3)
    cb.record_failure()
    cb.record_failure()
    assert not cb.is_open
    cb.record_failure()
    assert cb.is_open


def test_circuit_breaker_resets_on_success():
    cb = CircuitBreaker(threshold=3)
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    assert not cb.is_open