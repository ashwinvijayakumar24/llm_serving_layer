"""
The image content hash: one 128-bit number per (image file, model, processor
settings). It is the key of the image cache and the upper bits of every virtual
id (`virtual_ids.py`), so it decides when two requests may share work.

WHAT GOES INTO THE HASH, AND WHY
--------------------------------
  * A domain tag, so this hash can never collide with some other use of
    SHA-256 in the code base, and so the scheme can be versioned.
  * The model id and revision. Vectors from one model are meaningless to
    another.
  * A fingerprint of the processor settings (`ProcessorSettings.fingerprint()`
    in `preprocess.py`). The same file at `longest_edge` 768 and 1536 becomes
    a different number of different vectors.
  * The image's encoded bytes exactly as uploaded. Hashing the upload rather
    than the decoded pixels means a cache hit skips decoding too. The cost is
    that one picture saved as PNG and as JPEG gets two keys. That wastes a
    little work and can never mix up two images.

Each field is written with its length in front. Without lengths, the fields
("ab", "c") and ("a", "bc") would hash the same bytes.

128 bits is enough that an accidental collision is not a practical concern: at
a billion images the chance of any two sharing a hash is about 1e-21. SHA-256
is used (and truncated) because a deliberate collision must also be infeasible;
a user who could craft one could read another user's cached image state.
"""

from __future__ import annotations

import hashlib

__all__ = ["DOMAIN_TAG", "HASH_BITS", "image_hash", "hash_hex"]

DOMAIN_TAG = b"llm-serving-layer/image-hash/v1"
HASH_BITS = 128


def _field(data: bytes) -> bytes:
    return len(data).to_bytes(8, "big") + data


def image_hash(
    image_bytes: bytes,
    *,
    model_id: str,
    revision: str,
    processor_fingerprint: str,
) -> int:
    """
    SHA-256 over the tagged, length-prefixed fields, truncated to the first 128
    bits. Returns an integer in `[0, 2**128)`.
    """
    if not isinstance(image_bytes, bytes | bytearray | memoryview):
        raise TypeError("image_bytes must be the encoded file contents (bytes)")
    h = hashlib.sha256()
    h.update(_field(DOMAIN_TAG))
    h.update(_field(model_id.encode("utf-8")))
    h.update(_field(revision.encode("utf-8")))
    h.update(_field(processor_fingerprint.encode("utf-8")))
    h.update(_field(bytes(image_bytes)))
    return int.from_bytes(h.digest()[: HASH_BITS // 8], "big")


def hash_hex(hash128: int) -> str:
    """32 hexadecimal digits, for logs and metrics labels."""
    return f"{hash128:032x}"
