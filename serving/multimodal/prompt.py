"""
The prompt builder for image requests: turns "one image and a question" into
the exact list of token ids the model was trained on.

THE FORMAT (SmolVLM2 chat template, one user turn, image first)
--------------------------------------------------------------
    <|im_start|>User:<image>QUESTION<end_of_utterance>\\nAssistant:

and the processor then replaces the single `<image>` with the expansion below
(a 2 x 2 grid shown; real line breaks):

    <fake><row_1_col_1><image>x81<fake><row_1_col_2><image>x81
    <fake><row_2_col_1><image>x81<fake><row_2_col_2><image>x81

    <fake><global-img><image>x81<fake>

An image that was not split is only the last line. The newline that ends the
last row and the empty line after it are ONE token ("\\n\\n", id 1116); the
newline after every earlier row is id 198.

Only id 49190 (`<image>`) positions receive image vectors. The markers around
them keep their ordinary learned embeddings; they tell the model where each
tile sits.

TWO FORMS OF THE SAME PROMPT
----------------------------
  * Real ids: every image position holds 49190. This is what the Hugging Face
    processor produces, and the form the gate compares against it.
  * Virtual ids: every image position holds a negative integer naming the
    image and the position inside it (`virtual_ids.py`). This is what the
    serving layer carries, so the prefix cache can tell two images apart.

`real_ids` maps the second form back to the first.

WHY THE TEXT IS TOKENIZED IN PIECES
-----------------------------------
The builder takes the QUESTION's token ids, not a string. That is safe because
the question sits between two special tokens (`<fake_token_around_image>`
before, `<end_of_utterance>` after), and the tokenizer never merges text across
a special token. The fixed pieces around it were read from the model's
`tokenizer.json` and are constants here. The question must be tokenized
without a beginning-of-sequence token.

If the user turn starts with TEXT instead of an image, the template writes
`User: ` with a space, and that space merges into the first word's token. The
functions above this line in the file do not build that layout.

THE GENERAL CHAT LAYOUT (`chat_segments` and `build_chat_*`)
------------------------------------------------------------
The server needs more than "one image, then a question": a system message,
earlier turns, text before the image, several images. The model's chat template
covers all of them with one rule per message:

    <|im_start|>            once, at the very start
    {Role}:                 role with its first letter capitalised; the colon is
                            followed by a space UNLESS the message's first part
                            is an image
    parts                   text as written, `<image>` for each image, no
                            separator between parts
    <end_of_utterance>\n    after every message
    Assistant:              the generation prompt, no trailing space

`chat_segments` writes that string, cut at the images. Each text piece is then
tokenized on its own and each image is replaced by its expansion. Tokenizing
the pieces separately gives the same ids as tokenizing the whole string because
every image expansion starts and ends with the special token
`<fake_token_around_image>`, and a tokenizer never merges text across a special
token. A piece of user text that itself tokenizes to the `<image>` id is
refused: it would be an image position with no image behind it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from serving.multimodal import virtual_ids as vids
from serving.multimodal.tiles import TOKENS_PER_TILE, TileGrid, expansion_length

__all__ = [
    "IMAGE_TOKEN_ID",
    "FAKE_TOKEN_ID",
    "GLOBAL_IMG_TOKEN_ID",
    "ROW_COL_BASE_ID",
    "NEWLINE_ID",
    "DOUBLE_NEWLINE_ID",
    "IM_START_ID",
    "END_OF_UTTERANCE_ID",
    "USER_PREFIX_IDS",
    "ASSISTANT_SUFFIX_IDS",
    "MAX_GRID",
    "row_col_id",
    "expand_image_ids",
    "expand_image_virtual_ids",
    "build_prompt_ids",
    "build_prompt_virtual_ids",
    "real_ids",
    "image_position_count",
    "question_text_segments",
    "ImagePart",
    "chat_segments",
    "build_chat_ids",
    "build_chat_virtual_ids",
]

IMAGE_TOKEN_ID = 49190
FAKE_TOKEN_ID = 49189
GLOBAL_IMG_TOKEN_ID = 49152
ROW_COL_BASE_ID = 49153
"""`<row_1_col_1>`. The vocabulary holds a 6 x 6 block: id = base + 6(r-1) + (c-1)."""
NEWLINE_ID = 198
DOUBLE_NEWLINE_ID = 1116
IM_START_ID = 1
END_OF_UTTERANCE_ID = 49279
MAX_GRID = 6

USER_PREFIX_IDS: tuple[int, ...] = (IM_START_ID, 11126, 42)
"""`<|im_start|>` `User` `:` — no space after the colon because an image follows."""
ASSISTANT_SUFFIX_IDS: tuple[int, ...] = (END_OF_UTTERANCE_ID, NEWLINE_ID, 9519, 9531, 42)
"""`<end_of_utterance>` `\\n` `Ass` `istant` `:` — the generation prompt."""


def row_col_id(row: int, col: int) -> int:
    """Token id of `<row_{row}_col_{col}>`, both counted from 1."""
    if not (1 <= row <= MAX_GRID and 1 <= col <= MAX_GRID):
        raise ValueError(
            f"the vocabulary has row/column markers up to {MAX_GRID}x{MAX_GRID}, "
            f"asked for row {row} col {col}")
    return ROW_COL_BASE_ID + MAX_GRID * (row - 1) + (col - 1)


def _expand(grid: TileGrid, tile_fill) -> list[int]:
    """
    `tile_fill(t)` returns the 81 ids for tile number `t`. Tiles are numbered
    in the order the encoder receives them: grid tiles in reading order, then
    the global tile last.
    """
    ids: list[int] = []
    tile = 0
    if grid.split:
        for r in range(1, grid.rows + 1):
            for c in range(1, grid.cols + 1):
                ids.append(FAKE_TOKEN_ID)
                ids.append(row_col_id(r, c))
                ids.extend(tile_fill(tile))
                tile += 1
            ids.append(NEWLINE_ID if r < grid.rows else DOUBLE_NEWLINE_ID)
    ids.append(FAKE_TOKEN_ID)
    ids.append(GLOBAL_IMG_TOKEN_ID)
    ids.extend(tile_fill(tile))
    ids.append(FAKE_TOKEN_ID)
    assert len(ids) == expansion_length(grid), (len(ids), expansion_length(grid))
    return ids


def expand_image_ids(grid: TileGrid) -> list[int]:
    """One image as real token ids: markers plus 49190 at every image position."""
    fill = [IMAGE_TOKEN_ID] * TOKENS_PER_TILE
    return _expand(grid, lambda _tile: fill)


def expand_image_virtual_ids(grid: TileGrid, image_hash: int) -> list[int]:
    """
    One image with a virtual id at every image position. Position `i` of the
    image (0-based, counting only image positions, in prompt order) holds
    `virtual_ids.encode(image_hash, i)`, and row `i` of the image's encoded
    vectors `(n_tiles * 81, 2048)` belongs there.
    """
    if grid.image_tokens - 1 > vids.MAX_INDEX:
        raise ValueError(
            f"image needs {grid.image_tokens} positions; a virtual id can index "
            f"{vids.MAX_INDEX + 1}")
    return _expand(
        grid, lambda tile: vids.virtual_ids(image_hash, TOKENS_PER_TILE, tile * TOKENS_PER_TILE))


def build_prompt_ids(question_ids: Sequence[int], grid: TileGrid) -> list[int]:
    """
    Real ids for `<|im_start|>User:<image>QUESTION<end_of_utterance>\\nAssistant:`.
    Equal to the Hugging Face processor's `input_ids` for the same image shape.
    """
    return [*USER_PREFIX_IDS, *expand_image_ids(grid), *question_ids, *ASSISTANT_SUFFIX_IDS]


def build_prompt_virtual_ids(
    question_ids: Sequence[int], grid: TileGrid, image_hash: int
) -> list[int]:
    """The same prompt with a virtual id in place of every 49190."""
    return [*USER_PREFIX_IDS, *expand_image_virtual_ids(grid, image_hash),
            *question_ids, *ASSISTANT_SUFFIX_IDS]


def real_ids(ids: Iterable[int], placeholder: int = IMAGE_TOKEN_ID) -> list[int]:
    """Replace every virtual id by the placeholder id; real ids pass through."""
    return [placeholder if t < 0 else t for t in ids]


def image_position_count(ids: Iterable[int]) -> int:
    """How many positions of `ids` are image positions, in either form."""
    return sum(1 for t in ids if t < 0 or t == IMAGE_TOKEN_ID)


def question_text_segments(question: str) -> tuple[str, str, str]:
    """
    The prompt as three strings: before the image, the image placeholder, and
    after it. For checks against a tokenizer; the serving path uses the id
    constants above.
    """
    return "<|im_start|>User:", "<image>", f"{question}<end_of_utterance>\nAssistant:"


# ---------------------------------------------------------------------------
# The general chat layout
# ---------------------------------------------------------------------------

IM_START_TEXT = "<|im_start|>"
END_OF_UTTERANCE_TEXT = "<end_of_utterance>"
GENERATION_PROMPT_TEXT = "Assistant:"


class ImagePart:
    """
    An image inside a message's content. `index` says which entry of the
    `images` list given to `build_chat_*` it is; one image used twice in a
    conversation appears as two parts with the same index.
    """

    __slots__ = ("index",)

    def __init__(self, index: int):
        self.index = int(index)

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"ImagePart({self.index})"


def chat_segments(
    messages: Sequence[tuple[str, Sequence[str | ImagePart]]],
    add_generation_prompt: bool = True,
) -> list[str | ImagePart]:
    """
    The whole prompt as alternating text and images, following the model's chat
    template. `messages` is `(role, parts)` per message; a part is a string or
    an `ImagePart`. Adjacent text is merged, so the result never holds two
    strings in a row.
    """
    out: list[str | ImagePart] = []

    def text(piece: str) -> None:
        if not piece:
            return
        if out and isinstance(out[-1], str):
            out[-1] += piece
        else:
            out.append(piece)

    text(IM_START_TEXT)
    for role, parts in messages:
        image_first = bool(parts) and isinstance(parts[0], ImagePart)
        text(role.capitalize() + (":" if image_first else ": "))
        for part in parts:
            if isinstance(part, ImagePart):
                out.append(part)
            else:
                text(part)
        text(END_OF_UTTERANCE_TEXT + "\n")
    if add_generation_prompt:
        text(GENERATION_PROMPT_TEXT)
    return out


def _build_chat(messages, encode_text, expand, add_generation_prompt) -> list[int]:
    ids: list[int] = []
    for seg in chat_segments(messages, add_generation_prompt):
        if isinstance(seg, ImagePart):
            ids.extend(expand(seg.index))
            continue
        piece = [int(t) for t in encode_text(seg)]
        if IMAGE_TOKEN_ID in piece:
            raise ValueError(
                "message text contains the image placeholder token; send images as "
                "image parts, not as the text '<image>'")
        if any(t < 0 for t in piece):
            raise ValueError("the tokenizer returned a negative token id")
        ids.extend(piece)
    return ids


def build_chat_ids(
    messages: Sequence[tuple[str, Sequence[str | ImagePart]]],
    grids: Sequence[TileGrid],
    encode_text,
    add_generation_prompt: bool = True,
) -> list[int]:
    """
    Real ids for a whole conversation: what the Hugging Face processor returns
    as `input_ids`. `grids[i]` is the tile grid of image `i`; `encode_text`
    turns a string into token ids WITHOUT adding any special token of its own.
    """
    return _build_chat(messages, encode_text,
                       lambda i: expand_image_ids(grids[i]), add_generation_prompt)


def build_chat_virtual_ids(
    messages: Sequence[tuple[str, Sequence[str | ImagePart]]],
    images: Sequence[tuple[TileGrid, int]],
    encode_text,
    add_generation_prompt: bool = True,
) -> list[int]:
    """
    The same conversation with a virtual id at every image position.
    `images[i]` is `(grid, image_hash)`. An image that appears twice gets the
    same virtual ids both times, and both runs read the same vectors.
    """
    return _build_chat(messages, encode_text,
                       lambda i: expand_image_virtual_ids(*images[i]), add_generation_prompt)
