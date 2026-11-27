from typing import List, Literal, Optional
from pydantic import BaseModel, Field

CategoryType = Literal["Billing", "Technical", "Account", "Shipping", "Other"]
PriorityType = Literal["Low", "Medium", "High", "Urgent"]


class Ticket(BaseModel):
    id: str
    received_at: str
    customer: str
    subject: str
    body: str


class ModelPrediction(BaseModel):
    """Structured output schema for a single ticket."""
    category: CategoryType
    priority: PriorityType
    category_confidence: float = Field(ge=0.0, le=1.0)
    priority_confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(description="One concise sentence explaining the classification.")


class BatchTicketPrediction(ModelPrediction):
    ticket_id: str = Field(description="Exact ticket ID from the input, e.g. T-0001")


class BatchModelPrediction(BaseModel):
    predictions: List[BatchTicketPrediction]


class TriageDecision(BaseModel):
    ticket_id: str
    category: Optional[CategoryType] = None
    priority: Optional[PriorityType] = None
    needs_review: Literal["yes", "no"]
    review_reason: Optional[str] = None
    suggested_category: Optional[CategoryType] = None
    suggested_priority: Optional[PriorityType] = None
    category_confidence: Optional[float] = None
    priority_confidence: Optional[float] = None
    rationale: Optional[str] = None
    latency_ms: float = 0.0