"""Core data schemas for PRISM."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Timeframe = Literal["1m", "5m", "15m", "1h", "4h", "1d"]
Side = Literal["bid", "ask"]


class OHLCV(BaseModel):
    """Single OHLCV bar."""

    timestamp: datetime
    symbol: str
    exchange: str = "synthetic"
    timeframe: Timeframe = "1m"
    open: float
    high: float
    low: float
    close: float
    volume: float


class OrderBookLevel(BaseModel):
    price: float
    volume: float
    side: Side


class OrderBookSnapshot(BaseModel):
    timestamp: datetime
    symbol: str
    exchange: str
    bids: list[OrderBookLevel] = Field(default_factory=list)
    asks: list[OrderBookLevel] = Field(default_factory=list)
    sequence_id: int | None = None


class MCTComponentResult(BaseModel):
    """Output of a single MCT component computation."""

    timestamp: datetime
    symbol: str
    component: str  # "fisher_rao" | "wasserstein" | "persistent" | "causal" | "transfer"
    value: float
    metadata: dict = Field(default_factory=dict)


class MCTResult(BaseModel):
    """Combined Market Criticality Tensor output."""

    timestamp: datetime
    symbol: str
    kappa_fr: float
    w2: float = 0.0
    persistent_entropy: float = 0.0
    causal_emergence: float = 0.0
    transfer_entropy_grad: float = 0.0
    score: float
    regime: Literal["calm", "elevated", "critical"]
    confidence: float = Field(ge=0, le=1)
