import os
import random
import threading
import time
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import ValidationError

from src.config import (
    CIRCUIT_BREAKER_THRESHOLD,
    GEMINI_MODELS,
    MAX_RETRIES,
    MIN_REQUEST_INTERVAL_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BASE_DELAY_SECONDS,
)
from src.schemas import BatchModelPrediction, ModelPrediction, Ticket

SYSTEM_PROMPT = """You are a senior customer support triage specialist.
Classify EVERY incoming support ticket in the batch into exactly one category and one priority.
You MUST return one prediction object per ticket using its exact ticket_id.

Categories:
- Billing: invoices, payments, refunds, charges, subscriptions, pricing.
- Technical: bugs, hardware/software defects, setup issues, outages, crashes, errors.
- Account: login, password, profile changes, permissions, account deletion/closure, GDPR data requests.
- Shipping: delivery delays, wrong/missing/damaged items in transit, tracking, returns/exchanges.
- Other: general inquiries, business/reseller partnerships, feedback, or anything that does not fit above.

Priorities:
- Urgent: safety hazard, security breach/fraud, complete service outage, or severe immediate impact.
- High: core functionality broken, wrong/unusable product delivered, urgent billing error, or time-sensitive blocker.
- Medium: standard support issue, non-blocking bug, routine account change, or normal refund/invoice request.
- Low: general questions, feature requests, business inquiries, or minor non-urgent requests.

Confidence calibration:
- Provide honest category_confidence and priority_confidence between 0.0 and 1.0.
- Lower your confidence (< 0.75) if the ticket is ambiguous, spans multiple categories, lacks context, or has unclear urgency.
"""


class CircuitBreaker:
    """Thread-safe circuit breaker to fail fast if the AI API becomes unavailable."""

    def __init__(self, threshold: int = CIRCUIT_BREAKER_THRESHOLD):
        self._threshold = threshold
        self._consecutive_failures = 0
        self._is_open = False
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._threshold:
                self._is_open = True


class GeminiTicketClassifier:
    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")

        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=int(REQUEST_TIMEOUT_SECONDS * 1000)
            ),
        )
        self.circuit_breaker = CircuitBreaker()
        self._rate_lock = threading.Lock()
        self._last_request_time = 0.0

    def _wait_for_rate_limit(self) -> None:
        with self._rate_lock:
            elapsed = time.perf_counter() - self._last_request_time
            if elapsed < MIN_REQUEST_INTERVAL_SECONDS:
                time.sleep(MIN_REQUEST_INTERVAL_SECONDS - elapsed)
            self._last_request_time = time.perf_counter()

    def classify_batch(
        self, tickets: List[Ticket]
    ) -> Tuple[Dict[str, ModelPrediction], Optional[str], float]:
        """
        Classify a batch of tickets in a single API call with model fallback.
        Returns: (predictions_by_id, error_reason, batch_latency_ms)
        """
        if self.circuit_breaker.is_open:
            return {}, "circuit_breaker_open", 0.0

        ticket_blocks = []
        for t in tickets:
            ticket_blocks.append(
                f"---\n"
                f"Ticket ID: {t.id}\n"
                f"Customer: {t.customer}\n"
                f"Subject: {t.subject}\n"
                f"Body:\n{t.body}"
            )
        prompt = "Classify the following support tickets:\n\n" + "\n\n".join(ticket_blocks)

        start = time.perf_counter()
        last_error = "api_error"

        for model_name in GEMINI_MODELS:
            for attempt in range(MAX_RETRIES + 1):
                try:
                    self._wait_for_rate_limit()
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            response_mime_type="application/json",
                            response_schema=BatchModelPrediction,
                            temperature=0.1,
                        ),
                    )

                    if not response.text:
                        raise ValueError("Empty response from model")

                    batch_result = BatchModelPrediction.model_validate_json(response.text)
                    predictions_by_id: Dict[str, ModelPrediction] = {
                        item.ticket_id: ModelPrediction(
                            category=item.category,
                            priority=item.priority,
                            category_confidence=item.category_confidence,
                            priority_confidence=item.priority_confidence,
                            rationale=item.rationale,
                        )
                        for item in batch_result.predictions
                    }

                    self.circuit_breaker.record_success()
                    latency_ms = (time.perf_counter() - start) * 1000
                    return predictions_by_id, None, latency_ms

                except ValidationError:
                    last_error = "invalid_model_output"
                    break
                except Exception as exc:
                    err_name = type(exc).__name__.lower()
                    err_msg = str(exc).lower()

                    if "timeout" in err_name or "timeout" in err_msg or "deadline" in err_msg:
                        last_error = "api_timeout"
                    elif "429" in err_msg or "rate" in err_msg or "quota" in err_msg:
                        last_error = "api_rate_limited"
                        break  # Try next model immediately on quota exhaustion
                    elif "503" in err_msg or "unavailable" in err_msg:
                        last_error = "api_unavailable"
                        break  # Try next model immediately on overload
                    else:
                        last_error = f"api_error:{type(exc).__name__}"

                    if attempt < MAX_RETRIES:
                        delay = RETRY_BASE_DELAY_SECONDS * (2**attempt) + random.uniform(0, 0.5)
                        time.sleep(delay)

        self.circuit_breaker.record_failure()
        latency_ms = (time.perf_counter() - start) * 1000
        return {}, last_error, latency_ms