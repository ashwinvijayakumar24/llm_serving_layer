"""
Model profile: the per-model facts the serving path used to hard-code.

WHY THIS EXISTS
---------------
Until SmolVLM2, one model family was served and its facts were written where
they were used: the stop ids as a constant in three files, the tensor names as
string literals in the loader, the config as "whatever config.json says". A
second family breaks every one of those at once, and each breaks SILENTLY:

  wrong name prefix   -> the loader reports missing tensors (loud, good)
  wrong stop ids      -> generation never stops, or stops on an ordinary token
  aliased output head -> fluent, wrong text (SmolVLM2's head is NOT the
                         embedding table; Llama 3.2 1B's is)
  wrong head count    -> a shape error at best, a wrong split at worst

A profile is the one place those facts live. It is plain data: no torch, no
file reads beyond `config.json`, so it is importable from anywhere.

THE TWO PROFILES
----------------
                      LLAMA3                      SMOLVLM2
  text tensors        model.<x>                   model.text_model.<x>
  output head         tied if config.json says    never tied (own lm_head.weight)
  stop ids            128001, 128008, 128009      49279 (<end_of_utterance>)
  config              flat                        nested under "text_config",
                                                  head counts omitted
  image placeholder   none                        49190 (<image>)
  vision tensors      none                        model.vision_model.<x>
  connector tensors   none                        model.connector.<x>

INTERNAL NAMES DO NOT CHANGE
----------------------------
The loader translates checkpoint names to the names `LlamaServing` has always
indexed (`model.embed_tokens.weight`, `model.layers.0...`, `lm_head.weight`),
so the forward pass is the same code for both families.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ModelProfile",
    "LLAMA3",
    "SMOLVLM2",
    "PROFILES",
    "PROFILE_KEY",
    "LLAMA3_STOP_IDS",
    "detect_profile",
    "load_profile",
    "profile_of",
    "stop_ids_of",
]

# Matches engine/model_gpu.py:19 and the constants in engine_iface/runner.py and
# scheduler/scheduler.py; tests/test_model_profile.py asserts all agree.
LLAMA3_STOP_IDS = frozenset({128001, 128008, 128009})

# Key `load_config` writes into the flat config so the profile survives being
# passed around as a plain dict (to TP workers, into `LlamaServing`). A string,
# not the object, so the config stays JSON-serialisable.
PROFILE_KEY = "serving_profile"

# The name the internal weights dict uses for every text-model tensor.
INTERNAL_TEXT_PREFIX = "model."
LM_HEAD = "lm_head.weight"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    text_prefix: str
    """Checkpoint prefix of the language model's tensors (`model.` for Llama)."""
    stop_ids: frozenset[int]
    lm_head_tied: bool | None = None
    """
    None  -> trust `tie_word_embeddings` in config.json (Llama).
    False -> the head is its own tensor; the loader must load it and must never
             alias the embedding table, whatever config.json says.
    True  -> always tied.
    """
    text_config_key: str | None = None
    """Key in config.json holding the language model's config, None if flat."""
    config_defaults: tuple[tuple[str, Any], ...] = ()
    """Fields filled in when config.json omits them. Never override a present one."""
    image_token_id: int | None = None
    vision_prefix: str | None = None
    connector_prefix: str | None = None

    @property
    def has_vision(self) -> bool:
        return self.vision_prefix is not None

    @property
    def has_connector(self) -> bool:
        return self.connector_prefix is not None

    @property
    def is_multimodal(self) -> bool:
        return self.image_token_id is not None

    def text_config(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        """
        Raw config.json -> the flat language-model config the serving path reads.

        For a nested config the top-level `tie_word_embeddings` wins over the
        one inside `text_config`: the top level describes the whole model, and
        that is where the output head lives.
        """
        if self.text_config_key is None:
            cfg = dict(raw)
        else:
            if self.text_config_key not in raw:
                raise KeyError(
                    f"profile {self.name!r} expects config.json to nest the language "
                    f"model under {self.text_config_key!r}; keys present: {sorted(raw)[:8]}"
                )
            cfg = dict(raw[self.text_config_key])
            cfg["tie_word_embeddings"] = bool(raw.get("tie_word_embeddings", False))
        if "num_attention_heads" in cfg:
            # Hugging Face's own default: no grouped-query attention unless
            # stated. Applied BEFORE the profile defaults so a config that sets
            # only the head count does not pick up an unrelated KV-head default.
            cfg.setdefault("num_key_value_heads", cfg["num_attention_heads"])
        for key, value in self.config_defaults:
            cfg.setdefault(key, value)
        if self.lm_head_tied is not None:
            cfg["tie_word_embeddings"] = self.lm_head_tied
        cfg[PROFILE_KEY] = self.name
        return cfg

    def internal_name(self, checkpoint_name: str) -> str | None:
        """Checkpoint tensor name -> internal weights-dict name, None if not text."""
        if checkpoint_name == LM_HEAD:
            return LM_HEAD
        if checkpoint_name.startswith(self.text_prefix):
            return INTERNAL_TEXT_PREFIX + checkpoint_name[len(self.text_prefix):]
        return None

    def checkpoint_name(self, internal_name: str) -> str:
        """Inverse of `internal_name`, for error messages that name the real tensor."""
        if internal_name == LM_HEAD or not internal_name.startswith(INTERNAL_TEXT_PREFIX):
            return internal_name
        return self.text_prefix + internal_name[len(INTERNAL_TEXT_PREFIX):]

    def is_vision_tensor(self, checkpoint_name: str) -> bool:
        """True for encoder AND connector tensors (the two the image path needs)."""
        return any(p is not None and checkpoint_name.startswith(p)
                   for p in (self.vision_prefix, self.connector_prefix))


LLAMA3 = ModelProfile(
    name="llama3",
    text_prefix="model.",
    stop_ids=LLAMA3_STOP_IDS,
)

# docs/private/VLM_SERVING_PLAN.md §2.1. The checkpoint's text_config omits
# `num_attention_heads` and `num_key_value_heads`; the rest are listed so a
# trimmed config still loads, and are never applied over a value that is present.
SMOLVLM2 = ModelProfile(
    name="smolvlm2",
    text_prefix="model.text_model.",
    stop_ids=frozenset({49279}),                 # <end_of_utterance>
    lm_head_tied=False,
    text_config_key="text_config",
    config_defaults=(
        ("num_attention_heads", 32),
        ("num_key_value_heads", 32),
        ("hidden_size", 2048),
        ("num_hidden_layers", 24),
        ("intermediate_size", 8192),
        ("vocab_size", 49280),
        ("rope_theta", 130000.0),
        ("rms_norm_eps", 1e-5),
        ("max_position_embeddings", 8192),
    ),
    image_token_id=49190,                        # <image>
    vision_prefix="model.vision_model.",
    connector_prefix="model.connector.",
)

PROFILES: dict[str, ModelProfile] = {p.name: p for p in (LLAMA3, SMOLVLM2)}


def detect_profile(config: Mapping[str, Any]) -> ModelProfile:
    """
    Pick the profile for a config: a raw config.json, or a flat config that
    `load_config` already stamped with `PROFILE_KEY`.

    Anything that is not recognisably SmolVLM2 is Llama, which is what every
    config was before profiles existed — including the hand-written dicts in
    tests, so they keep working with no profile key.
    """
    stamped = config.get(PROFILE_KEY)
    if stamped is not None:
        try:
            return PROFILES[stamped]
        except KeyError:
            raise ValueError(
                f"unknown {PROFILE_KEY} {stamped!r}; known: {sorted(PROFILES)}"
            ) from None
    if config.get("model_type") == "smolvlm" or (
        "text_config" in config and "vision_config" in config
    ):
        return SMOLVLM2
    return LLAMA3


def profile_of(config: Mapping[str, Any] | None) -> ModelProfile:
    """Profile for a (possibly absent) flat config. Alias of `detect_profile`."""
    return LLAMA3 if config is None else detect_profile(config)


def stop_ids_of(config: Mapping[str, Any] | None) -> frozenset[int]:
    return profile_of(config).stop_ids


def load_profile(weights_path: str | Path) -> ModelProfile:
    """Profile for a checkpoint directory, read from its config.json."""
    return detect_profile(json.loads((Path(weights_path) / "config.json").read_text()))
