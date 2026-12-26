"""
Virtual ids: the integers that stand for image positions inside `prompt_ids`.

WHY THEY EXIST
--------------
The scheduler, chunked prefill, preemption, session retention and the radix
prefix cache all carry lists of integer token ids and compare them for
equality. An image position has no token id of its own: all 1,053 positions of
a photo hold the same placeholder id (49190), so two different photos of the
same shape would look identical to the prefix cache and one would be answered
with the other's cached state.

A virtual id fixes that without touching any of those components. At each image
position the prompt holds a NEGATIVE integer that encodes two things:

  * a 128-bit hash of the image's content (see `hashing.py`), and
  * the position's index inside that image, 0 for its first vector.

    virtual_id = -(1 + (hash128 << 11) + index)

Real token ids are never negative, so the sign alone tells the two apart. Equal
virtual ids mean "the same vector of the same image", which is exactly the
equality the prefix cache needs. Python integers have no size limit, so a
139-bit value is an ordinary dictionary key and list element.

Eleven index bits allow 2,048 positions per image. The largest image at the
default settings uses 1,377 (17 tiles of 81).

Virtual ids must never reach an embedding lookup: indexing a tensor with a
negative number does not fail in PyTorch, it reads from the end of the table.
Batch assembly maps them back to the placeholder id and records which vectors
to splice in.
"""

from __future__ import annotations

__all__ = [
    "INDEX_BITS",
    "MAX_INDEX",
    "HASH_BITS",
    "encode",
    "decode",
    "is_virtual",
    "virtual_ids",
]

INDEX_BITS = 11
MAX_INDEX = (1 << INDEX_BITS) - 1
HASH_BITS = 128
_INDEX_MASK = MAX_INDEX
_HASH_LIMIT = 1 << HASH_BITS


def encode(hash128: int, index: int) -> int:
    """The virtual id for vector `index` of the image whose hash is `hash128`."""
    if not 0 <= hash128 < _HASH_LIMIT:
        raise ValueError("image hash must be a non-negative integer below 2**128")
    if not 0 <= index <= MAX_INDEX:
        raise ValueError(f"image position index must be in 0..{MAX_INDEX}, got {index}")
    return -(1 + (hash128 << INDEX_BITS) + index)


def is_virtual(token_id: int) -> bool:
    """True for a virtual id, false for a real token id."""
    return token_id < 0


def decode(virtual_id: int) -> tuple[int, int]:
    """Inverse of `encode`: returns `(hash128, index)`."""
    if virtual_id >= 0:
        raise ValueError(f"{virtual_id} is a real token id, not a virtual id")
    value = -virtual_id - 1
    hash128 = value >> INDEX_BITS
    if hash128 >= _HASH_LIMIT:
        raise ValueError("virtual id is out of range for a 128-bit image hash")
    return hash128, value & _INDEX_MASK


def virtual_ids(hash128: int, count: int, start: int = 0) -> list[int]:
    """Virtual ids for positions `start .. start + count - 1` of one image."""
    if count < 0 or start < 0 or start + count - 1 > MAX_INDEX:
        raise ValueError(
            f"an image can hold at most {MAX_INDEX + 1} positions, "
            f"asked for {start}..{start + count - 1}")
    if not 0 <= hash128 < _HASH_LIMIT:
        raise ValueError("image hash must be a non-negative integer below 2**128")
    base = 1 + (hash128 << INDEX_BITS) + start
    return [-(base + i) for i in range(count)]
