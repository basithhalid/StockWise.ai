"""
src/domain/types.py
Explicit, typed business states and structured tool/service result envelopes.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class BusinessStatus(str, Enum):
    FOUND = "FOUND"
    NOT_FOUND = "NOT_FOUND"
    ZERO_STOCK = "ZERO_STOCK"
    NO_INVENTORY_RECORD = "NO_INVENTORY_RECORD"
    OUT_OF_STOCK = "OUT_OF_STOCK"
    NOT_LISTED = "NOT_LISTED"
    AMBIGUOUS = "AMBIGUOUS"
    STALE_DATA = "STALE_DATA"
    VALIDATION_ERROR = "VALIDATION_ERROR"


class BusinessResult(BaseModel):
    """Structured result envelope returned by all domain services and business-data tools."""

    status: BusinessStatus
    entity_type: str
    data: Any = None
    source: str = "database"
    last_updated: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    candidates: List[Dict[str, Any]] = Field(default_factory=list)
    message: Optional[str] = None
