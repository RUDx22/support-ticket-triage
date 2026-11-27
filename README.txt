# Support Ticket Triage Service

An AI-powered support ticket triage pipeline that classifies incoming tickets into categories (`Billing`, `Technical`, `Account`, `Shipping`, `Other`) and priorities (`Low`, `Medium`, `High`, `Urgent`), while routing uncertain, high-risk, or failed tickets safely to a human review queue.

## Architecture & Key Decisions

1. **Input Pre-Check:** Tickets with missing bodies or fewer than 15 characters of combined text are routed directly to human review without wasting an API call.
2. **Batched Structured Classification:** Uses Gemini (`gemini-3.7-flash` with automatic fallback to `gemini-3.6-flash` and `gemini-3.5-flash-lite`) with strict Pydantic JSON schema enforcement (`BatchModelPrediction`) processing 25 tickets per request to minimize latency and API quota usage.
3. **Asymmetric Risk & Safety Gate:** Because misclassifying an urgent ticket is costly, the router applies stricter confidence thresholds for higher priorities (`Urgent >= 0.85`, `High >= 0.80`, `Medium/Low >= 0.75`). Additionally, a deterministic keyword safety net flags tickets containing high-risk signals (e.g., outage, breach, fraud, fire/safety, legal) if the model assigns `Low` or `Medium` priority, forcing human review.
4. **Resilience & Fail-Safe Degradation:** Per-request timeouts, bounded exponential backoff retries, automatic model fallback on `429`/`503`, and a thread-safe **circuit breaker** ensure the pipeline never crashes or drops a ticket. Any API failure, timeout, or schema mismatch routes affected tickets cleanly to human review with an explicit reason code.

## Setup & Usage

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Run the triage pipeline:

```bash
python -m src.main
```

Run the unit test suite (covers edge cases, safety conflicts, API failures, and circuit breaker logic):

```bash
pytest -v
```

## Outputs

* **`results.csv`** — Required output (`id, category, priority, needs_review`). Category and priority are intentionally left blank when `needs_review=yes` so downstream automation cannot act on uncertain labels.
* **`human_review.csv`** — Prioritized queue for human agents containing the escalation reason, model's tentative suggestion, confidence scores, and rationale.
* **`summary_report.txt`** — End-of-run breakdown of auto-triage vs. escalation rates, category/priority distributions, escalation reasons, and latency metrics.

## Run Summary (300 Tickets)

==================================================
           SUPPORT TICKET TRIAGE REPORT           
==================================================
Total tickets processed : 300
Auto-triaged            : 281 (93.7%)
Sent to human review    : 19 (6.3%)

--- Auto-Triaged by Category ---
  Billing     : 69
  Technical   : 50
  Account     : 75
  Shipping    : 44
  Other       : 43

--- Auto-Triaged by Priority ---
  Urgent      : 24
  High        : 63
  Medium      : 122
  Low         : 72

--- Human Review Reasons ---
  low_category_confidence       : 15
  high_risk_keyword_conflict    : 2
  low_priority_confidence       : 2
  insufficient_text             : 1
  missing_body                  : 1

--- Operational Metrics ---
  API batch calls made    : 12
  Median batch latency    : 25532 ms
  95th pct batch latency  : 37580 ms
==================================================

---

## Design Note: Scaling to 50,000 Tickets/Day & 1-Month Monitoring

* **Decoupled Async Ingestion:** Replace batch CSV processing with an event-driven queue (e.g., AWS SQS or Kafka) feeding horizontally autoscaled stateless workers; 50,000 tickets/day averages ~35/min, so queuing absorbs traffic spikes without dropping tickets or overwhelming downstream APIs.
* **Tiered Hybrid Classification (Cost & Latency):** Train a lightweight, fast local classifier (e.g., fine-tuned DeBERTa/DistilBERT) on historical labeled tickets to handle the clear-cut ~75–80% of volume at <20 ms/ticket, escalating only borderline or low-confidence tickets to an LLM API before human review.
* **Fail-Safe Resilience & Dead-Letter Queues:** Enforce strict per-call timeouts, rate-limit-aware retries, multi-model/provider fallbacks, and a circuit breaker that fast-routes tickets directly to the human triage queue (with a deterministic high-risk keyword pre-sorter) during prolonged model outages.
* **Human Override Feedback Loop (Ground Truth):** Log every ticket where a human agent edits the AI's category or priority; track weekly precision/recall per class—specifically **Urgent recall** (missed urgent tickets)—as the primary indicator of real-world accuracy.
* **Stratified Random Audits:** Because human agents mainly review escalated tickets, sample a small stratified percentage (e.g., 2–5%) of *auto-triaged* tickets weekly—heavily weighted toward `Low`/`Medium` predictions—for blind QA review to catch silent false negatives.
* **Drift & Operational Alerting:** Monitor rolling distributions of predicted categories, priority ratios, confidence scores, escalation rates, and p95 latency; trigger alerts if escalation rate spikes, Urgent volume shifts abnormally, or input text embeddings drift (e.g., new product launches or emerging outages), signaling a need for prompt updates or model retraining.