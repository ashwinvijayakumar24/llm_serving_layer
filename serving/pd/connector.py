"""
KV transfer for disaggregated prefill/decode (Phase 1B).

THE MODEL: PULL, WITH LEASES
----------------------------
The prefill server computes a prompt's KV, emits the first token, and then
HOLDS the blocks under a lease instead of freeing them. It hands back a
`KVSourceDesc`: which blocks, how many tokens, which transport can reach them,
and when the lease runs out. The decode server allocates its own blocks, PULLS
the KV into them, and tells the prefill server to release. A lease that is
never released (decode crashed, client went away) expires on its own, so a lost
release costs the prefill server memory for at most the lease duration — never
forever. vLLM's NixlPullConnector uses the same shape (30 s default lease); the
alternative, SGLang's push into pre-allocated decode pages, needs the decode
side to reserve memory before prefill starts.

TWO TRANSPORTS
--------------
  cuda_ipc   Same node. The prefill server publishes CUDA IPC handles for its
             KV pool tensors once; the decode server maps them and copies
             blocks device-to-device (NVLink or PCIe peer-to-peer). No host hop.
  host       Any node. The prefill server gathers the blocks to host memory and
             serves the bytes; the decode server uploads them. Slow by design:
             it is the baseline the IPC number is compared against, and the
             path that works across machines without RDMA.

WHAT IS CHECKED
---------------
A KV block is only meaningful under the same layout: block size, layer count,
KV heads, head dim and dtype must match on both sides, and the token count
must fill exactly the pulled blocks. `check_compatible` refuses a mismatch
before any byte moves — a silent layout mismatch is fluent garbage, not an
error.

SECURITY NOTE
-------------
IPC handles are exchanged as pickles. That is acceptable only between
processes that already trust each other on one node (the decode server only
maps handles from peers it was configured with); it is not a network protocol.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = [
    "KVLayout",
    "KVSourceDesc",
    "HostKV",
    "IpcKV",
    "KVConnector",
    "layout_of",
    "check_compatible",
    "gather_to_host",
    "pack_host_kv",
    "unpack_host_kv",
    "export_ipc_handles",
]


@dataclass(frozen=True)
class KVLayout:
    block_size: int
    num_layers: int
    n_kv_heads: int
    head_dim: int
    dtype: str

    def as_dict(self) -> dict:
        return dict(block_size=self.block_size, num_layers=self.num_layers,
                    n_kv_heads=self.n_kv_heads, head_dim=self.head_dim, dtype=self.dtype)


def layout_of(backend, block_size: int) -> KVLayout:
    pool = backend.k_pool[0]
    # Pools are (num_blocks, block_size, n_kv_heads, head_dim) for both backends.
    return KVLayout(block_size=block_size, num_layers=backend.num_layers,
                    n_kv_heads=int(pool.shape[-2]), head_dim=int(pool.shape[-1]),
                    dtype=str(pool.dtype).replace("torch.", ""))


@dataclass
class KVSourceDesc:
    """What the prefill server hands back: enough to pull, and to refuse a bad pull."""

    lease_id: str
    block_ids: list[int]
    num_tokens: int
    layout: dict
    transport: str                  # "cuda_ipc" | "host"
    endpoint: str = ""              # base URL of the prefill server
    expires_in_s: float = 30.0
    peer_id: str = ""               # identifies the prefill pool for IPC mapping

    def as_dict(self) -> dict:
        return dict(lease_id=self.lease_id, block_ids=list(self.block_ids),
                    num_tokens=self.num_tokens, layout=self.layout, transport=self.transport,
                    endpoint=self.endpoint, expires_in_s=self.expires_in_s,
                    peer_id=self.peer_id)

    @classmethod
    def from_dict(cls, d: dict) -> KVSourceDesc:
        return cls(**d)


@dataclass
class HostKV:
    """Host-staged payload: k/v as (layers, n_blocks, block_size, heads, dim) tensors."""

    k: torch.Tensor
    v: torch.Tensor


@dataclass
class IpcKV:
    """Device-to-device pull from a mapped peer pool."""

    peer_id: str
    src_block_ids: list[int]


def check_compatible(src_layout: dict, dst: KVLayout, num_tokens: int, n_blocks: int) -> None:
    mine = dst.as_dict()
    diff = {k: (src_layout.get(k), v) for k, v in mine.items() if src_layout.get(k) != v}
    if diff:
        raise ValueError(f"KV layout mismatch (source, destination): {diff}")
    want = -(-num_tokens // dst.block_size)
    if want != n_blocks:
        raise ValueError(f"{num_tokens} tokens need {want} blocks of {dst.block_size}; "
                         f"source offers {n_blocks}")


# ---------------------------------------------------------------------------
# prefill side
# ---------------------------------------------------------------------------


def gather_to_host(backend, block_ids: list[int]) -> HostKV:
    pool = backend.k_pool[0]
    idx = torch.as_tensor(block_ids, dtype=torch.long, device=pool.device)
    k = torch.stack([backend.k_pool[layer][idx] for layer in range(backend.num_layers)]).cpu()
    v = torch.stack([backend.v_pool[layer][idx] for layer in range(backend.num_layers)]).cpu()
    return HostKV(k=k, v=v)


def pack_host_kv(kv: HostKV) -> bytes:
    """Raw tensors via torch.save into bytes. Same trust domain caveat as IPC."""
    buf = io.BytesIO()
    torch.save({"k": kv.k.contiguous(), "v": kv.v.contiguous()}, buf)
    return buf.getvalue()


def unpack_host_kv(data: bytes) -> HostKV:
    d = torch.load(io.BytesIO(data), weights_only=True)
    return HostKV(k=d["k"], v=d["v"])


def export_ipc_handles(backend) -> list[tuple[Any, Any]]:
    """Per layer, (k, v) reductions a peer process rebuilds with `fn(*args)`."""
    from torch.multiprocessing.reductions import reduce_tensor

    return [(reduce_tensor(backend.k_pool[layer]), reduce_tensor(backend.v_pool[layer]))
            for layer in range(backend.num_layers)]


# ---------------------------------------------------------------------------
# decode side: the executor calls pull() while replaying an InjectKV op
# ---------------------------------------------------------------------------


@dataclass
class KVConnector:
    peers: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = field(default_factory=dict)
    stats: dict[str, float] = field(default_factory=lambda: {
        "pulls": 0, "blocks": 0, "bytes": 0, "seconds": 0.0})

    def map_peer(self, peer_id: str, handles: list[tuple[Any, Any]]) -> None:
        """Rebuild a peer's pool tensors from IPC reductions. Once per peer."""
        if peer_id in self.peers:
            return
        self.peers[peer_id] = [(kf(*ka), vf(*va)) for (kf, ka), (vf, va) in handles]

    def map_local(self, peer_id: str, backend) -> None:
        """Same-process peer (tests, single-process P/D): alias the pool directly."""
        self.peers[peer_id] = [(backend.k_pool[layer], backend.v_pool[layer])
                               for layer in range(backend.num_layers)]

    def pull(self, source, dst_block_ids, backend) -> None:
        import time

        t0 = time.perf_counter()
        dst = list(dst_block_ids)
        didx = torch.as_tensor(dst, dtype=torch.long, device=backend.k_pool[0].device)
        if isinstance(source, HostKV):
            if source.k.shape[1] != len(dst):
                raise ValueError(f"host KV has {source.k.shape[1]} blocks, {len(dst)} allocated")
            for layer in range(backend.num_layers):
                backend.k_pool[layer][didx] = source.k[layer].to(backend.k_pool[layer].device)
                backend.v_pool[layer][didx] = source.v[layer].to(backend.v_pool[layer].device)
            nbytes = source.k.numel() * source.k.element_size() * 2
        elif isinstance(source, IpcKV):
            pools = self.peers.get(source.peer_id)
            if pools is None:
                raise KeyError(f"peer {source.peer_id!r} not mapped")
            if len(source.src_block_ids) != len(dst):
                raise ValueError("src/dst block counts differ")
            sdev = pools[0][0].device
            sidx = torch.as_tensor(source.src_block_ids, dtype=torch.long, device=sdev)
            nbytes = 0
            for layer, (sk, sv) in enumerate(pools):
                kb, vb = sk[sidx], sv[sidx]
                backend.k_pool[layer][didx] = kb.to(backend.k_pool[layer].device,
                                                    non_blocking=True)
                backend.v_pool[layer][didx] = vb.to(backend.v_pool[layer].device,
                                                    non_blocking=True)
                nbytes += (kb.numel() + vb.numel()) * kb.element_size()
            if backend.k_pool[0].is_cuda:
                torch.cuda.synchronize(backend.k_pool[0].device)
        else:
            raise TypeError(f"unknown KV source {type(source).__name__}")
        self.stats["pulls"] += 1
        self.stats["blocks"] += len(dst)
        self.stats["bytes"] += nbytes
        self.stats["seconds"] += time.perf_counter() - t0
