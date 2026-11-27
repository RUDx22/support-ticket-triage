from typing import Optional
from src.config import (
    HIGH_RISK_PATTERNS,
    MIN_CATEGORY_CONFIDENCE,
    MIN_PRIORITY_CONFIDENCE,
    MIN_TEXT_LENGTH,
)
from src.schemas import ModelPrediction, Ticket, TriageDecision


def check_input_quality(ticket: Ticket) -> Optional[str]:
    """Return an escalation reason if the ticket text is missing or too sparse."""
    subject = (ticket.subject or "").strip()
    body = (ticket.body or "").strip()

    if not body:
        return "missing_body"
    if len(subject) + len(body) < MIN_TEXT_LENGTH:
        return "insufficient_text"
    return None


def has_high_risk_signal(ticket: Ticket) -> bool:
    """Detect keywords indicating potential safety, security, outage, or legal urgency."""
    combined = f"{ticket.subject}\n{ticket.body}"
    return any(pattern.search(combined) for pattern in HIGH_RISK_PATTERNS)


def route_ticket(
    ticket: Ticket,
    prediction: Optional[ModelPrediction],
    error_reason: Optional[str] = None,
    latency_ms: float = 0.0,
) -> TriageDecision:
    """Apply safety rules and confidence thresholds to decide auto-triage vs human review."""
    if error_reason or prediction is None:
        return TriageDecision(
            ticket_id=ticket.id,
            needs_review="yes",
            review_reason=error_reason or "missing_prediction",
            latency_ms=latency_ms,
        )

    reasons = []

    if prediction.category_confidence < MIN_CATEGORY_CONFIDENCE:
        reasons.append(f"low_category_confidence({prediction.category_confidence:.2f})")

    required_prio_conf = MIN_PRIORITY_CONFIDENCE[prediction.priority]
    if prediction.priority_confidence < required_prio_conf:
        reasons.append(f"low_priority_confidence({prediction.priority_confidence:.2f})")

    # Asymmetric risk check: never let a high-risk keyword slip through as Low/Medium
    if has_high_risk_signal(ticket) and prediction.priority in ("Low", "Medium"):
        reasons.append("high_risk_keyword_conflict")

    if reasons:
        return TriageDecision(
            ticket_id=ticket.id,
            category=None,
            priority=None,
            needs_review="yes",
            review_reason="; ".join(reasons),
            suggested_category=prediction.category,
            suggested_priority=prediction.priority,
            category_confidence=prediction.category_confidence,
            priority_confidence=prediction.priority_confidence,
            rationale=prediction.rationale,
            latency_ms=latency_ms,
        )

    return TriageDecision(
        ticket_id=ticket.id,
        category=prediction.category,
        priority=prediction.priority,
        needs_review="no",
        suggested_category=prediction.category,
        suggested_priority=prediction.priority,
        category_confidence=prediction.category_confidence,
        priority_confidence=prediction.priority_confidence,
        rationale=prediction.rationale,
        latency_ms=latency_ms,
    )