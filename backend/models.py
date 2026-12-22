"""Pydantic request / response schemas."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Bucket = Literal["known", "unknown", "noise", "ambiguous"]


class ObservationMetadata(BaseModel):
    lat: Optional[float] = Field(None, ge=-90, le=90)
    lon: Optional[float] = Field(None, ge=-180, le=180)
    elevation: Optional[float] = Field(None, ge=-500, le=9000, description="metres above sea level")
    habitat: Optional[str] = None
    time_of_day: Optional[Literal["dawn", "day", "dusk", "night"]] = None
    site: Optional[str] = None
    notes: Optional[str] = None
    sensor: Optional[str] = None
    weather: Optional[str] = None


class SettingsUpdate(BaseModel):
    known_threshold: Optional[float] = Field(None, ge=0.3, le=0.99)
    novelty_threshold: Optional[float] = Field(None, ge=0.2, le=0.95)
    min_signal_quality: Optional[float] = Field(None, ge=0.0, le=0.9)
    min_snr_db: Optional[float] = Field(None, ge=-5, le=20)
    reroute: bool = True


class ReviewRequest(BaseModel):
    action: Literal["confirm", "relabel", "mark_unknown", "mark_noise", "new_taxon"]
    label: Optional[str] = None          # species id for relabel
    name: Optional[str] = None           # display name for new_taxon
    note: Optional[str] = None
    reviewer: Optional[str] = "ecologist"


class ClusterTagRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    note: Optional[str] = None
    reviewer: Optional[str] = "ecologist"


class ObservationSummary(BaseModel):
    id: str
    created_at: str
    modality: str
    bucket: Bucket
    label: Optional[str]
    label_name: Optional[str]
    iucn: Optional[str]
    priority: float
    novelty: float
    risk: float
    anomaly: float
    certainty: float
    conflict: bool
    cluster_id: Optional[str]
    cluster_name: Optional[str]
    site: Optional[str]
    habitat: Optional[str]
    elevation: Optional[float]
    lat: Optional[float]
    lon: Optional[float]
    time_of_day: Optional[str]
    review_status: str
    verdict: Optional[str]
    flags: list[str]
    source: str = ""
    region: Optional[str] = None
    family: Optional[str] = None
    atlas_key: Optional[str] = None
