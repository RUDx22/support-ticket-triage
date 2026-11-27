import re

CATEGORIES = ("Billing", "Technical", "Account", "Shipping", "Other")
PRIORITIES = ("Low", "Medium", "High", "Urgent")

# Primary + fallback models (tried in order on 503/429/timeout)
GEMINI_MODELS = (
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

BATCH_SIZE = 25
REQUEST_TIMEOUT_SECONDS = 45.0
MAX_RETRIES = 1
RETRY_BASE_DELAY_SECONDS = 3.0
MIN_REQUEST_INTERVAL_SECONDS = 4.0

# Circuit breaker: stop calling API if consecutive batches fail
CIRCUIT_BREAKER_THRESHOLD = 3

# Asymmetric confidence thresholds
MIN_CATEGORY_CONFIDENCE = 0.75
MIN_PRIORITY_CONFIDENCE = {
    "Low": 0.75,
    "Medium": 0.75,
    "High": 0.80,
    "Urgent": 0.85,
}

# Minimum combined character length to attempt automated triage
MIN_TEXT_LENGTH = 15

# High-risk signal patterns: if a ticket matches these but the model assigns
# Low or Medium priority, flag a safety conflict and escalate to a human.
HIGH_RISK_PATTERNS = [
    re.compile(r"\b(outage|down|unusable|critical|emergency|urgent|asap)\b", re.I),
    re.compile(r"\b(hacked|breach|unauthorized|fraud|stolen|compromised)\b", re.I),
    re.compile(r"\b(fire|smoke|sparks|overheating|safety|hazard|shock)\b", re.I),
    re.compile(r"\b(lawyer|legal|lawsuit|gdpr|regulator|chargeback)\b", re.I),
]