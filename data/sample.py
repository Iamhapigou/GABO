"""Compatibility records for the supplied TextPreprocessor and graph builder.

The original data/sample.py was not included. These containers implement the
fields read and constructed by the supplied source; they contain no text
cleaning, tokenization, filtering, or attack logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RawSample:
    sample_id: str | int
    text: str
    label: int
    task_type: str = "classification"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessedText:
    raw_text: str
    tokens: list[str]
    lower_tokens: list[str]
    lemmas: list[str]
    pos_tags: list[str]
    dep_tags: list[str]
    head_ids: list[int]
    is_alpha: list[bool]
    is_stop: list[bool]
    attackable_mask: list[bool]
    attackable_token_indices: list[int]


@dataclass
class ProcessedSample:
    sample_id: str | int
    text: str
    label: int
    task_type: str
    processed: ProcessedText
    meta: dict[str, Any] = field(default_factory=dict)
