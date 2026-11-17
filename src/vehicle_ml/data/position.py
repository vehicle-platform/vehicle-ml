"""Position-column filter, a port of vehicle-server's `vehicle_server/position.py`.

Invariant 7: position (lat/lon/height) must never reach a model. The rule is the
server's (D-076), so a column the server refuses never reaches training either: a
horizontal token anywhere in the name refuses it, and so does a vertical token
(``gps_altitude_m``, ``height_msl``) unless the name ends in ``change``
(``derived.altitude_change`` is a barometric change since key-on, not a position).
Keep it in sync with vehicle-server and vehicle-mcp (audit B-7).
"""

from __future__ import annotations

import re

_HORIZONTAL_TOKENS = frozenset({"lat", "latitude", "lon", "lng", "longitude", "ecef"})
_VERTICAL_TOKENS = frozenset({"alt", "altitude", "height", "hmsl"})
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


def is_position_name(name: str) -> bool:
    """True when a column name looks like a GPS position component (server rule)."""
    plain = [token for token in _TOKEN_SPLIT.split(name.lower()) if token]
    split = [token for token in _TOKEN_SPLIT.split(_CAMEL_BOUNDARY.sub("_", name).lower()) if token]
    tokens = set(plain) | set(split)
    if tokens & _HORIZONTAL_TOKENS:
        return True
    relative = bool(plain) and plain[-1] == "change"
    return bool(tokens & _VERTICAL_TOKENS) and not relative


def drop_position_columns(columns: list[str]) -> list[str]:
    """Return the columns that are safe to hand to a model."""
    return [column for column in columns if not is_position_name(column)]
