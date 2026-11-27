import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

from src.classifier import GeminiTicketClassifier
from src.config import BATCH_SIZE
from src.router import check_input_quality, route_ticket
from src.schemas import Ticket, TriageDecision


def load_tickets(csv_path: Path, limit: int | None = None) -> List[Ticket]:
    tickets: List[Ticket] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append(
                Ticket(
                    id=(row.get("id") or "").strip(),
                    received_at=(row.get("received_at") or "").strip(),
                    customer=(row.get("customer") or "").strip(),
                    subject=(row.get("subject") or "").strip(),
                    body=(row.get("body") or "").strip(),
                )
            )
            if limit and len(tickets) >= limit:
                break
    return tickets


def write_results_csv(decisions: List[TriageDecision], output_path: Path) -> None:
    """Exact output contract required by README.txt."""
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "category", "priority", "needs_review"])
        for d in decisions:
            if d.needs_review == "yes":
                writer.writerow([d.ticket_id, "", "", "yes"])
            else:
                writer.writerow([d.ticket_id, d.category, d.priority, "no"])


def write_human_review_csv(
    tickets_by_id: Dict[str, Ticket],
    decisions: List[TriageDecision],
    output_path: Path,
) -> None:
    """Detailed queue for human agents with escalation reasons and model hints."""
    priority_rank = {"Urgent": 0, "High": 1, "Medium": 2, "Low": 3, None: 4}
    escalated = [d for d in decisions if d.needs_review == "yes"]
    escalated.sort(key=lambda d: (priority_rank.get(d.suggested_priority, 4), d.ticket_id))

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "received_at",
                "customer",
                "subject",
                "review_reason",
                "suggested_category",
                "suggested_priority",
                "category_confidence",
                "priority_confidence",
                "rationale",
            ]
        )
        for d in escalated:
            t = tickets_by_id[d.ticket_id]
            writer.writerow(
                [
                    d.ticket_id,
                    t.received_at,
                    t.customer,
                    t.subject,
                    d.review_reason or "",
                    d.suggested_category or "",
                    d.suggested_priority or "",
                    f"{d.category_confidence:.2f}" if d.category_confidence is not None else "",
                    f"{d.priority_confidence:.2f}" if d.priority_confidence is not None else "",
                    d.rationale or "",
                ]
            )


def build_summary_report(decisions: List[TriageDecision], batch_latencies_ms: List[float]) -> str:
    total = len(decisions)
    auto_handled = [d for d in decisions if d.needs_review == "no"]
    escalated = [d for d in decisions if d.needs_review == "yes"]

    cat_counts = Counter(d.category for d in auto_handled)
    prio_counts = Counter(d.priority for d in auto_handled)

    reason_counts: Counter[str] = Counter()
    for d in escalated:
        for part in (d.review_reason or "unknown").split("; "):
            clean_reason = part.split("(")[0]
            reason_counts[clean_reason] += 1

    p50 = statistics.median(batch_latencies_ms) if batch_latencies_ms else 0.0
    p95 = (
        sorted(batch_latencies_ms)[int(len(batch_latencies_ms) * 0.95) - 1]
        if len(batch_latencies_ms) >= 2
        else p50
    )

    lines = [
        "==================================================",
        "           SUPPORT TICKET TRIAGE REPORT           ",
        "==================================================",
        f"Total tickets processed : {total}",
        f"Auto-triaged            : {len(auto_handled)} ({len(auto_handled)/total*100:.1f}%)",
        f"Sent to human review    : {len(escalated)} ({len(escalated)/total*100:.1f}%)",
        "",
        "--- Auto-Triaged by Category ---",
    ]
    for cat in ("Billing", "Technical", "Account", "Shipping", "Other"):
        lines.append(f"  {cat:<12}: {cat_counts[cat]}")

    lines.append("")
    lines.append("--- Auto-Triaged by Priority ---")
    for prio in ("Urgent", "High", "Medium", "Low"):
        lines.append(f"  {prio:<12}: {prio_counts[prio]}")

    lines.append("")
    lines.append("--- Human Review Reasons ---")
    if reason_counts:
        for reason, count in reason_counts.most_common():
            lines.append(f"  {reason:<30}: {count}")
    else:
        lines.append("  None")

    lines.append("")
    lines.append("--- Operational Metrics ---")
    lines.append(f"  API batch calls made    : {len(batch_latencies_ms)}")
    lines.append(f"  Median batch latency    : {p50:.0f} ms")
    lines.append(f"  95th pct batch latency  : {p95:.0f} ms")
    lines.append("==================================================")
    return "\n".join(lines)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Support Ticket Triage Service")
    parser.add_argument("--input", default="data/tickets.csv", help="Path to input CSV")
    parser.add_argument("--output", default="results.csv", help="Path to required results CSV")
    parser.add_argument("--review-output", default="human_review.csv", help="Path to human review queue CSV")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N tickets (for testing)")
    args = parser.parse_args()

    tickets = load_tickets(Path(args.input), limit=args.limit)
    tickets_by_id = {t.id: t for t in tickets}
    classifier = GeminiTicketClassifier()

    decisions_by_id: Dict[str, TriageDecision] = {}
    valid_tickets: List[Ticket] = []

    # 1. Pre-check input quality before spending API calls
    for t in tickets:
        quality_issue = check_input_quality(t)
        if quality_issue:
            decisions_by_id[t.id] = route_ticket(t, prediction=None, error_reason=quality_issue)
        else:
            valid_tickets.append(t)

    # 2. Process valid tickets in batches
    batches = [valid_tickets[i : i + BATCH_SIZE] for i in range(0, len(valid_tickets), BATCH_SIZE)]
    print(f"Triaging {len(tickets)} tickets ({len(valid_tickets)} valid across {len(batches)} batches)...", flush=True)

    batch_latencies_ms: List[float] = []
    for idx, batch in enumerate(batches, start=1):
        preds_by_id, error_reason, latency_ms = classifier.classify_batch(batch)
        if latency_ms > 0:
            batch_latencies_ms.append(latency_ms)

        per_ticket_latency = latency_ms / len(batch) if batch else 0.0
        for t in batch:
            if error_reason:
                decisions_by_id[t.id] = route_ticket(
                    t, prediction=None, error_reason=error_reason, latency_ms=per_ticket_latency
                )
            elif t.id not in preds_by_id:
                decisions_by_id[t.id] = route_ticket(
                    t, prediction=None, error_reason="missing_from_batch", latency_ms=per_ticket_latency
                )
            else:
                decisions_by_id[t.id] = route_ticket(
                    t, prediction=preds_by_id[t.id], error_reason=None, latency_ms=per_ticket_latency
                )

        print(f"  Completed batch {idx}/{len(batches)} ({len(batch)} tickets) in {latency_ms:.0f} ms", flush=True)

    ordered_decisions = [decisions_by_id[t.id] for t in tickets]

    write_results_csv(ordered_decisions, Path(args.output))
    write_human_review_csv(tickets_by_id, ordered_decisions, Path(args.review_output))

    report = build_summary_report(ordered_decisions, batch_latencies_ms)
    print("\n" + report)
    Path("summary_report.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()