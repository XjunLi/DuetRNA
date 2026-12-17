"""Base-relationship annotation and relation self-consistency utilities."""

from .metrics import relation_self_consistency, relation_summary
from .reference import collect_records, evaluate_records

__all__ = [
    "collect_records",
    "evaluate_records",
    "relation_self_consistency",
    "relation_summary",
]
