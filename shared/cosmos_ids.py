"""Encode ids for use as Cosmos DB ids (NoSQL document `id`, Gremlin vertex id and `/pk`).

Cosmos DB rejects `/`, `\\`, `?` and `#` in ids, and every Workday `job_id` and `company_id`
contains `/` (e.g. `workday:23andme:/job/Palo-Alto-HQ/...`). These characters are
percent-encoded, `%` first, so the encoding is reversible and ids without them are unchanged.

Only Cosmos ids are encoded: documents keep the original value in `job_id` / `company_id`,
and exchange files and joins always use the original ids (docs/design.md section 5).
"""

from __future__ import annotations

# "%" must come first when encoding and last when decoding.
_ESCAPES = [("%", "%25"), ("/", "%2F"), ("\\", "%5C"), ("?", "%3F"), ("#", "%23")]


def encode_cosmos_id(value: str) -> str:
    """Return `value` with the characters Cosmos DB rejects in ids percent-encoded."""
    for char, code in _ESCAPES:
        value = value.replace(char, code)
    return value


def decode_cosmos_id(value: str) -> str:
    """Reverse `encode_cosmos_id`."""
    for char, code in reversed(_ESCAPES):
        value = value.replace(code, char)
    return value
