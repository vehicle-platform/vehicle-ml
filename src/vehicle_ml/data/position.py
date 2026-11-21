"""Position-column filter (invariant 7, D-076): position must never reach a model.

The rule lives in vehicle-defs (``privacy/position_rule.yaml``, generated
``vehicle_defs.position``, T22); this module re-exports it so call sites keep one import.
"""

from __future__ import annotations

from vehicle_ml.defs import position as _rule

is_position_name = _rule.is_position_name
drop_position_columns = _rule.drop_position_columns

__all__ = ["drop_position_columns", "is_position_name"]
