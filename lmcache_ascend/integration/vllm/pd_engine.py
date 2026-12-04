# SPDX-License-Identifier: Apache-2.0
"""Explicitly assembled PD transfer engine for the MP+PD connector.

Key design decision 2: the PD leg is NOT a storage backend registered
through ``CreateStorageBackends`` — that path belongs to the in-process
line and would double-account storage with the MP server (storage is
owned by the standalone lmcache server in MP mode). Instead the
``AscendPDBackend`` sender/receiver capability surface is instantiated
directly here and driven from the connector hooks:

* P (``kv_producer``) side: ``wait_for_save`` copies the chunk-aligned
  token range computed this step out of vLLM's paged pool into sender
  MemObjs and submits them via ``batched_submit_put_task`` (push mode:
  remote allocation -> hccl/hixl batched_write; no proxy notification
  — an external router gates the decode request on the prefill
  response itself).
* D (``kv_consumer``) side: the receiver mixin accepts incoming writes
  into its NPU buffer autonomously (its alloc handler and channel
  threads); the connector walks the chunk keys to observe how much of a
  request's prefix has arrived and reports the number to the scheduler
  (worker -> scheduler metadata), where it lands in the ledger's
  ``pd_tokens`` — the observation feed for the Step-5 merge.

The delivery plan (发货单: receiver host/ports, req id) is self-built
on the producer from the static ``pd_peer_*`` config (1P1D static
topology); no per-request transfer params are required.

All PD configuration comes from ``kv_connector_extra_config`` using the
same key names as the in-process YAML (``pd_buffer_size``,
``pd_peer_host``, ...); ``pd_role`` is derived from ``kv_role``
(``kv_producer`` -> sender, ``kv_consumer`` -> receiver; ``kv_both``
needs the Step-6 "both" assembly and is rejected for now).
"""

# Standard
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional
import copy
import threading
import time

# Third Party
from lmcache.integration.vllm.lmcache_mp_connector import (
    get_group_tokens_per_block,
)
from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPWorkerMetadata
from lmcache.integration.vllm.utils import mla_enabled
from lmcache.logging import init_logger as _lmcache_init_logger
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.logger import init_logger
import torch

# First Party
from lmcache_ascend.v1.lmcache_v056.metadata import LMCacheMetadata
from lmcache_ascend.v1.lmcache_v056.token_database import ChunkedTokenDatabase
from lmcache_ascend.v1.mp_pd.group_geometry import (
    build_group_geometries,
    flat_state_page_view,
)
from lmcache_ascend.v1.npu_connector.npu_connectors import VLLMPagedMemNPUConnectorV2
from lmcache_ascend.v1.storage_backend.pd.backend import AscendPDBackend
from lmcache_ascend.v1.storage_backend.utils import release_memory_objects

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorWorkerMetadata,
    )
    from vllm.v1.request import Request

logger = init_logger(__name__)
_pd_logger = _lmcache_init_logger(__name__)


@dataclass
class PDTransferSpec:
    """Scheduler-side 发货单 bookkeeping for one request.

    Self-built on the producer from the static peer config
    (``pd_peer_host`` / ``pd_peer_init_port`` / ``pd_peer_alloc_port``)
    -- the router-orchestrated flow carries no per-request transfer
    params. ``sent_end`` tracks how much of the prompt has been handed
    to the worker for PD delivery.
    """

    req_id: str
    receiver_host: str
    receiver_init_port: list
    receiver_alloc_port: list
    num_prompt_tokens: int
    sent_end: int = 0


@dataclass
class PDSendInstruction:
    """Scheduler -> worker send order for one request, one step.

    Doubles as the sender's ``transfer_spec``: the attribute names below
    are exactly those read by
    ``AscendPDSenderMixin.batched_submit_put_task``.
    """

    req_id: str
    receiver_host: str
    receiver_init_port: list
    receiver_alloc_port: list
    token_ids: list
    block_ids: list
    block_size: int
    start: int
    end: int
    is_last_prefill: bool = False
    # Per-engine-group block ids (hybrid models): engine-group index ->
    # that group's block ids in token-block order. ``block_ids`` above
    # stays the primary (attention) group for the single-shape paths;
    # ``None`` keeps the legacy single-group behavior.
    group_block_ids: Optional[dict] = None


@dataclass
class MPPDWorkerMetadata(LMCacheMPWorkerMetadata):
    """Worker -> scheduler report extended with PD receive observation.

    ``pd_received``: per-request arrived prefix lengths (Step 4
    observation, mostly logging/verification).

    ``pd_arrived_keys``: incrementally reported string forms of the
    chunk keys newly present in the receiver buffer (Step 5). The
    scheduler derives request chunk keys itself and walks this set, so
    the worker never needs to know about waiting requests.

    ``pd_loaded``: per-request prefix length that the worker has
    CONSECUTIVELY landed into vLLM's paged pool without error (the
    store-through feature stores exactly this range -- anything less
    would persist blocks whose D2D load failed). ``aggregate()`` keeps
    the max per request: TP workers land the same instruction in
    parallel, and the smallest safe value across ranks is bounded by
    each rank's own ledger-driven instruction anyway.

    ``pd_removed_keys``: string forms of chunk keys whose receiver-
    buffer staging copies were released after landing. The scheduler
    retires them from the arrival set so the union walk never trusts a
    freed copy; repeat content resolves through APC / L1 instead (the
    alloc-time L1 oracle skips re-transfers of stored chunks).
    """

    pd_received: dict[str, int] = field(default_factory=dict)
    pd_arrived_keys: list = field(default_factory=list)
    pd_loaded: dict[str, int] = field(default_factory=dict)
    pd_removed_keys: list = field(default_factory=list)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "MPPDWorkerMetadata":
        merged = super().aggregate(other)
        out = MPPDWorkerMetadata(
            completed_store_requests=merged.completed_store_requests,
            failed_store_requests=merged.failed_store_requests,
        )
        out.pd_received.update(self.pd_received)
        out.pd_received.update(getattr(other, "pd_received", {}))
        out.pd_arrived_keys = self.pd_arrived_keys + getattr(
            other, "pd_arrived_keys", []
        )
        out.pd_removed_keys = self.pd_removed_keys + getattr(
            other, "pd_removed_keys", []
        )
        for src in (self.pd_loaded, getattr(other, "pd_loaded", {})):
            for req_id, end in src.items():
                out.pd_loaded[req_id] = max(out.pd_loaded.get(req_id, 0), end)
        return out


@dataclass
class PDLoadInstruction:
    """Scheduler -> worker order to land arrived PD chunks into vLLM's
    paged pool (D side, Step 5). Ranges beyond the L1 reach only."""

    request_id: str
    token_ids: list
    block_ids: list
    block_size: int
    start: int
    end: int
    # Per-engine-group block ids (hybrid models), mirroring
    # PDSendInstruction; ``block_ids`` above stays the primary
    # (attention) group. None keeps the single-group behavior.
    group_block_ids: Optional[dict] = None
    # Shared null (sentinel) block id captured from vLLM's block
    # pool. A restore-point state slot landing on the null block
    # would silently lose the state, so the load fails closed.
    null_block_id: Optional[int] = None
    # Liveness order: the scheduler issued this request's load
    # but the worker never acknowledged it. The worker hands the
    # request's blocks back as failed so vLLM recomputes them
    # instead of waiting forever.
    recompute: bool = False


def _key_str(key) -> str:
    return key if isinstance(key, str) else key.to_string()


class _ObjTensorView:
    """Minimal MemoryObj surface for per-group V2 transfers.

    The V2 gather/scatter kernels read ``tensor`` (the destination or
    source view) and ``metadata`` (format checks only). A combined
    object's per-group slice is re-viewed to the group's own storage
    shape and wrapped in this shim so each group rides its own kernel
    launch without disturbing the combined object itself.
    """

    def __init__(self, metadata, tensor):
        self.metadata = metadata
        self.tensor = tensor


def build_pd_chunk_db(vllm_config: "VllmConfig", extra: dict) -> tuple:
    """Chunk-key database shared by all three derivation points.

    The P worker (sender keys), the D worker (arrival bookkeeping), and
    the D scheduler (union-prefix walk) must derive byte-identical
    ``CacheEngineKey`` objects for the same tokens, so they all build
    the database through this one function from the same config
    surface. Returns ``(token_db, chunk_size)``.
    """
    model_cfg = vllm_config.model_config
    parallel_cfg = vllm_config.parallel_config
    chunk_size = int(extra.get("chunk_size", 256))
    try:
        # Third Party
        from vllm.utils.torch_utils import get_kv_cache_torch_dtype
    except ImportError:
        # Third Party
        from vllm.utils import get_kv_cache_torch_dtype

    kv_dtype = get_kv_cache_torch_dtype(
        vllm_config.cache_config.cache_dtype, model_cfg.dtype
    )
    use_mla = mla_enabled(model_cfg)
    db_config = SimpleNamespace(
        chunk_size=chunk_size,
        save_unfull_chunk=bool(extra.get("save_unfull_chunk", True)),
        remote_url=None,
        enable_pd=True,
        pre_caching_hash_algorithm="builtin",
        get_extra_config_value=lambda key, default=None: extra.get(
            key, default
        ),
    )
    db_metadata = SimpleNamespace(
        model_name=model_cfg.model,
        world_size=parallel_cfg.world_size,
        worker_id=parallel_cfg.rank,
        kv_dtype=kv_dtype,
        use_mla=use_mla,
    )
    return ChunkedTokenDatabase(db_config, db_metadata), chunk_size


class L1QueryOracle:
    """Receiver-side batched "is this chunk in L1" probe.

    Answers, for a token range of one request, which LMCache server
    chunks (in the server's own chunk size / hash space) are already
    resident in the decoder's local L1. Used by the PD alloc handler to
    skip re-transmission of chunks the decoder can serve from its own
    cache: the alloc thread and the scheduler's lookup pipeline query
    the same server, so "alloc says present" implies "scheduler lookup
    hits" and the ledger marks the range L1 -- no P-not-sent /
    D-not-hit hole exists.

    Transport: the stock v0.5.6 MP server RPCs ``p2p_lookup_and_lock``
    -> ``p2p_query_lookup_results`` -> ``p2p_unlock_objects``
    (P2PController is registered unconditionally; ``skip_l2`` makes the
    lookup a pure L1-residency check that completes immediately, gaps
    allowed, per key). Keys are derived with the fleet's TokenHasher
    exactly the way the server derives them from a store's token ids,
    so a mismatched hash/chunk configuration degrades to "not present"
    (the sender re-transmits) rather than misbehaving.

    Every failure path fails open: an oracle that cannot answer is an
    oracle that says "no".
    """

    def __init__(
        self,
        server_url: str,
        zmq_context: Any,
        *,
        model_name: str,
        kv_rank: int,
        chunk_size: int,
        hash_algorithm: str,
        kv_shape: Any,
        kv_dtype: Any,
        cache_salt: str = "",
        timeout: float = 2.0,
    ) -> None:
        # Third Party
        from lmcache.v1.common.token_hasher import TokenHasher

        self._server_url = server_url
        self._zmq_context = zmq_context
        self._model_name = model_name
        self._kv_rank = kv_rank
        self._cache_salt = cache_salt
        self._timeout = timeout
        self._hasher = TokenHasher(
            chunk_size=chunk_size, hash_algorithm=hash_algorithm
        )
        self._kv_shape = kv_shape
        self._kv_dtype = kv_dtype
        self._req_client = None
        # The oracle runs on the receiver's alloc REP thread, but keep a
        # lock anyway: the req_client's ZMQ socket must never be shared
        # concurrently, and close() may come from another thread.
        self._lock = threading.Lock()
        self.chunk_size = chunk_size
        logger.info(
            "L1 query oracle ready: server=%s chunk=%d hash=%s",
            server_url,
            chunk_size,
            hash_algorithm,
        )

    # ------------------------------------------------------------------

    def _client(self):
        if self._req_client is None:
            # Third Party
            from lmcache.v1.client.transport.factory import RequestClientFactory

            self._req_client = RequestClientFactory.create(
                self._server_url, context=self._zmq_context
            )
        return self._req_client

    def present_server_chunks(
        self, token_ids: list, start: int, end: int
    ) -> frozenset:
        """Indexes of server chunks covering [start, end) that are
        L1-resident (absolute chunk indexes from token 0)."""
        cs = self.chunk_size
        first = start // cs
        # A trailing partial chunk can never be an L1 hit (the server
        # only serves complete chunks), so floor the end.
        last = end // cs
        if last <= first or not token_ids:
            return frozenset()
        try:
            with self._lock:
                return self._query_locked(token_ids, first, last)
        except Exception as e:  # noqa: BLE001 - fail open by contract
            logger.debug("L1 oracle: query failed, treating as miss (%r)", e)
            return frozenset()

    def _query_locked(
        self, token_ids: list, first: int, last: int
    ) -> frozenset:
        # Third Party
        from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey

        hashes = self._hasher.compute_chunk_hashes(
            token_ids, start=first * self.chunk_size, end=last * self.chunk_size
        )
        if not hashes:
            return frozenset()
        keys = [
            ObjectKey(
                chunk_hash=chunk_hash,
                model_name=self._model_name,
                kv_rank=self._kv_rank,
                object_group_id=0,
                cache_salt=self._cache_salt,
            )
            for chunk_hash in hashes
        ]
        client = self._client()
        layout = {
            0: MemoryLayoutDesc(
                shapes=[self._kv_shape], dtypes=[self._kv_dtype]
            )
        }
        task_id = client.p2p_lookup_and_lock(keys, layout).result(
            timeout=self._timeout
        )
        # skip_l2 lookups complete inline; the poll loop only guards a
        # busy server. The job is single-consumption: stop at the first
        # non-None reply.
        addresses = None
        deadline = time.monotonic() + self._timeout
        while addresses is None and time.monotonic() < deadline:
            addresses = client.p2p_query_lookup_results(task_id).result(
                timeout=self._timeout
            )
            if addresses is None:
                time.sleep(0.001)
        if addresses is None:
            return frozenset()
        found = {
            i
            for i, addr in enumerate(addresses)
            if addr is not None and addr.is_valid()
        }
        if found:
            try:
                client.p2p_unlock_objects(
                    [keys[i] for i in sorted(found)]
                ).result(timeout=self._timeout)
            except Exception:  # noqa: BLE001 - locks age out server-side
                logger.debug("L1 oracle: unlock best-effort failed")
        return frozenset(first + i for i in found)

    def close(self) -> None:
        with self._lock:
            client, self._req_client = self._req_client, None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass


class PDEngine:
    """Explicit assembly of the AscendPDBackend capability surface.

    Worker-role only. Constructed lazily in ``register_kv_caches`` (where
    the model config is resolvable) and never through
    ``CreateStorageBackends``.
    """

    VALID_SAVE_POLICIES = ("both", "pd_only", "l1_only")

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole):
        self.vllm_config = vllm_config
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        self._extra: dict = kv_transfer_config.kv_connector_extra_config or {}
        kv_role = kv_transfer_config.kv_role
        self.pd_role = {
            "kv_producer": "sender",
            "kv_consumer": "receiver",
        }.get(kv_role)
        self.chunk_size = int(self._extra.get("chunk_size", 256))
        self.save_unfull_chunk = bool(self._extra.get("save_unfull_chunk", True))
        self.save_policy = str(self._extra.get("pd_save_policy", "both")).lower()
        if self.save_policy not in self.VALID_SAVE_POLICIES:
            raise ValueError(
                f"pd_save_policy must be one of {self.VALID_SAVE_POLICIES}, "
                f"got {self._extra.get('pd_save_policy')!r}"
            )
        self._config = self._build_config_shim()
        self.backend: Optional[AscendPDBackend] = None
        self.metadata: Optional[LMCacheMetadata] = None
        self.token_db: Optional[ChunkedTokenDatabase] = None
        self.npu_connector: Optional[Any] = None
        self.fmt: Optional[Any] = None
        self.assembled = False
        # Latency tracing (``pd_trace``): the last send's breakdown.
        self.trace_enabled = bool(self._extra.get("pd_trace", False))
        self.last_send_timing: Optional[dict] = None
        self._l1_oracle: Optional[L1QueryOracle] = None

    @classmethod
    def maybe_create(
        cls, vllm_config: "VllmConfig", role: KVConnectorRole
    ) -> Optional["PDEngine"]:
        """Return an engine for worker roles when PD is configured."""
        kv_transfer_config = vllm_config.kv_transfer_config
        extra = (kv_transfer_config.kv_connector_extra_config or {}) if (
            kv_transfer_config is not None
        ) else {}
        if "pd_buffer_size" not in extra:
            return None
        if role != KVConnectorRole.WORKER:
            return None
        engine = cls(vllm_config, role)
        if engine.pd_role is None:
            logger.warning(
                "PD leg requested (pd_buffer_size set) but kv_role=%s is "
                "not supported yet (needs kv_producer/kv_consumer; "
                "kv_both arrives with Step 6); PD leg disabled.",
                kv_transfer_config.kv_role,
            )
            return None
        return engine

    def _build_config_shim(self) -> SimpleNamespace:
        """Attribute surface read by AscendPDBackend / PDConfig / the
        chunk token database, filled from kv_connector_extra_config."""
        extra = self._extra

        def get_extra_config_value(key, default=None):
            return extra.get(key, default)

        default_peer_host = None
        if self.pd_role == "sender" and not extra.get(
            "pd_pull_mode", False
        ):
            default_peer_host = "localhost"

        shim = SimpleNamespace(
            pd_role=self.pd_role,
            pd_buffer_size=int(extra["pd_buffer_size"]),
            pd_buffer_device=extra.get("pd_buffer_device", "npu"),
            pd_peer_host=extra.get("pd_peer_host", default_peer_host),
            pd_peer_init_port=extra.get("pd_peer_init_port"),
            pd_peer_alloc_port=extra.get("pd_peer_alloc_port"),
            pd_peer_query_port=extra.get("pd_peer_query_port"),
            # Inert None values only: upstream v0.5.6's
            # PDConfig.from_cache_engine_config reads these attributes
            # unconditionally. The skip flag below keeps the base
            # class from connecting any proxy (router-orchestrated
            # deployment; no disagg proxy exists).
            pd_proxy_host=None,
            pd_proxy_port=None,
            pd_skip_proxy_notification=True,
            pd_use_cpu_offload=bool(extra.get("pd_use_cpu_offload", False)),
            pd_pull_mode=bool(extra.get("pd_pull_mode", False)),
            pd_delay_pull=bool(extra.get("pd_delay_pull", False)),
            pd_alloc_fail_backoff_ttl=float(
                extra.get("pd_alloc_fail_backoff_ttl", 2.0)
            ),
            pd_pull_done_port=extra.get("pd_pull_done_port"),
            pd_cpu_buffer_size=extra.get("pd_cpu_buffer_size"),
            transfer_channel=extra.get("transfer_channel", "hccl"),
            chunk_size=self.chunk_size,
            save_unfull_chunk=self.save_unfull_chunk,
            remote_url=None,
            enable_pd=True,
            pre_caching_hash_algorithm="builtin",
        )
        shim.get_extra_config_value = get_extra_config_value
        return shim

    def assemble(self, kv_caches: dict) -> None:
        """Build the backend, chunk key database, and NPU copy connector."""
        if self.assembled:
            return
        vllm_config = self.vllm_config
        model_cfg = vllm_config.model_config
        parallel_cfg = vllm_config.parallel_config
        try:
            # Third Party
            from vllm.utils.torch_utils import get_kv_cache_torch_dtype
        except ImportError:
            # Third Party
            from vllm.utils import get_kv_cache_torch_dtype

        kv_dtype = get_kv_cache_torch_dtype(
            vllm_config.cache_config.cache_dtype, model_cfg.dtype
        )
        geometries = build_group_geometries(
            kv_caches, kv_dtype, self.chunk_size
        )
        self.kv_group_geometries = geometries
        # Per-VLLM-group token spans: the recurrent group's block
        # table must be indexed with its OWN tokens-per-block,
        # never the attention block size. Resolved once here;
        # the per-instruction resolver maps groups.
        self._group_tpb: list = []
        if geometries is not None:
            self._group_tpb = get_group_tokens_per_block(
                vllm_config,
                getattr(vllm_config, "kv_cache_config", None),
            )
        if geometries and any(g.recurrent for g in geometries):
            if not self._group_tpb:
                raise NotImplementedError(
                    "PD hybrid transfer needs per-group "
                    "tokens-per-block from vLLM's kv_cache_config;"
                    " refusing to index the recurrent block table"
                    " with the attention block size"
                )
            logger.info(
                "PD group tokens-per-block: %s", self._group_tpb
            )
        attn_count = (
            sum(1 for g in geometries if not g.recurrent)
            if geometries is not None
            else 0
        )
        rec_count = (
            sum(1 for g in geometries if g.recurrent)
            if geometries is not None
            else 0
        )
        if geometries is not None and (attn_count < 1 or rec_count > 1):
            parts = []
            for group in geometries:
                kind = " recurrent" if group.recurrent else ""
                if group.mla:
                    kind += " mla"
                parts.append(
                    f"layers={list(group.layer_indices)} "
                    f"shape={tuple(group.shape)} "
                    f"dtype={group.dtype}{kind}"
                )
            raise NotImplementedError(
                "PD transfer needs at least one attention group and "
                f"at most one recurrent group; got {len(geometries)}: "
                + "; ".join(parts)
            )
        if geometries is None:
            # Unclassifiable caches (e.g. exotic layouts): keep the
            # legacy model-config geometry, unchanged.
            logger.warning(
                "PD: not every registered KV cache could be "
                "classified; hybrid grouping is unavailable and the "
                "legacy model-config geometry applies"
            )
            num_layers = model_cfg.get_num_layers(parallel_cfg)
            num_kv_heads = model_cfg.get_num_kv_heads(parallel_cfg)
            head_size = model_cfg.get_head_size()
            use_mla = mla_enabled(model_cfg)
            kv_shape = (
                num_layers,
                1 if use_mla else 2,
                self.chunk_size,
                num_kv_heads,
                head_size,
            )
        else:
            # Attention sorts first; several attention groups (e.g.
            # DeepSeek V4: dense-MLA layers + DSA layers with different
            # flat widths) ride one combined object per boundary.
            attn_groups = [g for g in geometries if not g.recurrent]
            use_mla = any(g.mla for g in attn_groups)
            kv_shape = attn_groups[0].shape
            kv_dtype = attn_groups[0].dtype
            logger.info(
                "PD KV groups: %d attention, %d recurrent, "
                "use_mla=%s; primary shape=%s dtype=%s",
                attn_count,
                rec_count,
                use_mla,
                tuple(kv_shape),
                kv_dtype,
            )
        metadata = LMCacheMetadata(
            model_name=model_cfg.model,
            world_size=parallel_cfg.world_size,
            local_world_size=parallel_cfg.world_size,
            worker_id=parallel_cfg.rank,
            local_worker_id=parallel_cfg.rank,
            kv_dtype=kv_dtype,
            kv_shape=kv_shape,
            use_mla=use_mla,
            role=self.pd_role,
            served_model_name=model_cfg.served_model_name,
            engine_id=getattr(
                vllm_config.kv_transfer_config, "engine_id", None
            ),
            kv_connector_extra_config=self._extra,
        )
        self.metadata = metadata
        self.backend = AscendPDBackend(
            self._config, metadata, group_geometries=geometries
        )
        if self._l1_oracle is not None:
            self.backend.l1_oracle = self._l1_oracle
        self.token_db, self.chunk_size = build_pd_chunk_db(
            vllm_config, self._extra
        )
        self.save_unfull_chunk = bool(
            self._extra.get("save_unfull_chunk", True)
        )
        self.fmt = getattr(self.backend, "_fmt", None)
        self._reported_keys: set = set()
        self._removed_pending: set = set()
        device = torch.device(
            f"npu:{parallel_cfg.rank % torch.npu.device_count()}"
        )
        self.npu_connector = VLLMPagedMemNPUConnectorV2.from_metadata(
            metadata, False, device
        )
        # One NPU-connector instance per ATTENTION group (in geometry
        # order). Each instance caches its own kvcaches pointer table,
        # so per-group transfers stay isolated; recurrent groups copy
        # opaque page bytes and need no instance. Group 0 aliases the
        # legacy single-connector attribute.
        self.npu_connectors: list = [self.npu_connector]
        if geometries is not None:
            for group in geometries[1:]:
                if group.recurrent:
                    continue
                group_meta = copy.copy(metadata)
                group_meta.kv_shape = group.shape
                group_meta.use_mla = group.mla
                self.npu_connectors.append(
                    VLLMPagedMemNPUConnectorV2.from_metadata(
                        group_meta, False, device
                    )
                )
        self.assembled = True
        logger.info(
            "PD engine assembled: role=%s chunk=%d channel=%s",
            self.pd_role,
            self.chunk_size,
            self._config.transfer_channel,
        )

    # ------------------------------------------------------------------
    # Sender (P side)
    # ------------------------------------------------------------------

    def execute_send(
        self, instr: PDSendInstruction, kvcaches: dict
    ) -> None:
        """Copy [instr.start, instr.end) out of vLLM's paged pool and
        submit the chunks to the receiver named on the instruction."""
        self.last_send_timing = None
        if self.backend is None or self.token_db is None:
            logger.error("PD engine not assembled; dropping send for %s", instr.req_id)
            return
        keys: list = []
        starts: list = []
        ends: list = []
        for start, end, key in self.token_db.process_tokens(
            tokens=instr.token_ids
        ):
            if start >= instr.end:
                break
            if end <= instr.start:
                continue
            keys.append(key)
            starts.append(max(start, instr.start))
            ends.append(min(end, instr.end))
        if not keys:
            return

        token_dim = self.fmt.token_dim() if self.fmt is not None else 2
        attn_specs, (rec_group, rec_block_ids, rec_tpb) = (
            self._resolve_group_layout(
                instr.req_id, instr.group_block_ids
            )
        )
        multi_attn = len(attn_specs) > 1

        objs: list = []
        for s, e in zip(starts, ends, strict=False):
            width = self.chunk_size if e - s >= self.chunk_size else e - s
            if not multi_attn and rec_group is None:
                shape = list(self.metadata.kv_shape)
                shape[token_dim] = width
                obj = self.backend.allocate(
                    torch.Size(shape), self.metadata.kv_dtype, self.fmt
                )
            else:
                # One combined object per boundary: every attention
                # group's (narrowed) chunk slice first, the recurrent
                # state page appended after (opaque bytes; the buffer
                # page layout matches: get_size_bytes sums the list).
                shapes = []
                dtypes = []
                for group, _ids, _v2 in attn_specs:
                    gshape = list(group.shape)
                    gshape[token_dim] = width
                    shapes.append(torch.Size(gshape))
                    dtypes.append(group.dtype)
                if rec_group is not None:
                    shapes.append(rec_group.shape)
                    dtypes.append(rec_group.dtype)
                obj = self.backend.allocate(shapes, dtypes, self.fmt)
            if obj is None:
                logger.error(
                    "PD send: allocation failed for req %s chunk [%d,%d); "
                    "sending the %d chunks allocated so far",
                    instr.req_id,
                    s,
                    e,
                    len(objs),
                )
                break
            objs.append(obj)
        if not objs:
            return
        if len(objs) < len(keys):
            keys = keys[: len(objs)]
            starts = starts[: len(objs)]
            ends = ends[: len(objs)]

        gather_started = time.perf_counter()
        slots = []
        block_ids = instr.block_ids
        block_size = instr.block_size
        for pos in range(instr.end):
            slots.append(
                block_ids[pos // block_size] * block_size + pos % block_size
            )
        slot_mapping = torch.tensor(slots, dtype=torch.long)
        try:
            slot_mapping = slot_mapping.to("npu", non_blocking=True)
        except Exception:
            pass

        result = None
        if multi_attn:
            self._gather_multi_attn(
                objs, starts, ends, kvcaches, attn_specs,
                instr.block_size, instr.end,
            )
        else:
            gather_kvcaches = kvcaches
            if rec_group is not None:
                # The NPU connector's pointer table is built from
                # attention entries only; recurrent pools are gathered
                # below as opaque page bytes.
                gather_kvcaches = [
                    kvcaches[i] for i in attn_specs[0][0].layer_indices
                ]
            result = self.npu_connector.batched_from_gpu(
                objs,
                starts,
                ends,
                kvcaches=gather_kvcaches,
                slot_mapping=slot_mapping,
            )
        if rec_group is not None:
            # Only the instruction's LAST boundary carries
            # a state page, gathered while its block is the
            # runner's live tail (early boundaries' blocks may
            # already be retired or reused at gather time, so
            # their pages would read garbage -- even another
            # request's state). The decoder's restore point is
            # always some instruction's last boundary, so the
            # earlier pages are never consumed; under the uniform
            # object composition they ride along as dead bytes.
            self._gather_state_pages(
                objs[-1:], ends[-1:], kvcaches, rec_group,
                rec_block_ids, rec_tpb,
            )
        gather_ms = (time.perf_counter() - gather_started) * 1000.0
        if isinstance(result, float):
            logger.debug(
                "PD copy-out for req %s: %d chunks in %.3fs",
                instr.req_id,
                len(objs),
                result,
            )
        # The upstream batched_submit_put_task contract has the CALLER
        # release the allocation reference when the call returns (the
        # storage_manager does it on the in-process path). PDEngine
        # bypasses the storage manager, so it must act as that caller:
        # the push sub-method's own up/down pair is net zero, and this
        # final release retires the allocate() reference on every path
        # (sent, already-sent, alloc-failed, backoff-skip, exception).
        self.backend.trace_enabled = self.trace_enabled
        submit_started = time.perf_counter()
        try:
            self.backend.batched_submit_put_task(
                keys, objs, transfer_spec=instr
            )
        finally:
            release_memory_objects(objs)
        if self.trace_enabled:
            push = getattr(self.backend, "last_push_timing", None) or {}
            self.last_send_timing = {
                "chunks": len(objs),
                "gather_ms": gather_ms,
                "alloc_ms": push.get("alloc_ms"),
                "write_ms": push.get("write_ms"),
                "submit_ms": (time.perf_counter() - submit_started)
                * 1000.0,
            }
        logger.info(
            "PD SEND req=%s range=[%d,%d) chunks=%d tokens=%d",
            instr.req_id,
            instr.start,
            instr.end,
            len(objs),
            instr.end - instr.start,
        )

    # ------------------------------------------------------------------
    # Receiver (D side)
    # ------------------------------------------------------------------

    def _resolve_group_layout(
        self, req_id: str, group_block_ids: Optional[dict]
    ) -> tuple:
        """Resolve per-group transfer specs for a send/load instruction.

        Returns ``(attn_specs, rec_spec)`` where ``attn_specs`` is a
        list of ``(group, block_ids, npu_connector)`` in geometry order
        and ``rec_spec`` is ``(group, block_ids, tokens_per_block)``
        or ``(None, None, 0)``. The recurrent tokens-per-block comes
        from vLLM via ``get_group_tokens_per_block``:
        indexing its block table with the attention block size
        would misplace state pages whenever the two differ.

        Each geometry group's vLLM block-id index is verified against
        the engine's KV cache config (layer-name membership). The
        single-group case falls back to the primary group's ids, so the
        legacy paths run unchanged.
        """
        geometries = self.kv_group_geometries or []
        attn_groups = [g for g in geometries if not g.recurrent]
        rec_group = next((g for g in geometries if g.recurrent), None)
        if not attn_groups and rec_group is None:
            return [], (None, None, 0)

        ids = group_block_ids or {}
        if len(ids) != len(geometries):
            raise ValueError(
                f"PD hybrid transfer for req {req_id}: instruction "
                f"carries {len(ids)} block-id groups but the engine "
                f"derived {len(geometries)} KV groups; per-group block "
                "ids must match one-to-one"
            )

        def _vllm_idx(group):
            kv_cache_config = getattr(
                self.vllm_config, "kv_cache_config", None
            )
            vllm_groups = (
                getattr(kv_cache_config, "kv_cache_groups", None)
                if kv_cache_config is not None
                else None
            )
            if vllm_groups:
                names = set(group.layer_names)
                for group_idx, vllm_group in enumerate(vllm_groups):
                    layer_names = set(
                        getattr(vllm_group, "layer_names", None) or []
                    )
                    if names and names.issubset(layer_names):
                        return group_idx
                raise ValueError(
                    "PD hybrid transfer: no vLLM KV cache group "
                    f"holds the layers {sorted(names)}"
                )
            if len(geometries) == 1:
                return 0
            raise ValueError(
                "PD hybrid transfer: kv_cache_config is unavailable "
                "and multi-group block ids cannot be identified for "
                f"req {req_id}"
            )

        attn_specs = []
        for group_idx, group in enumerate(attn_groups):
            block_ids = ids.get(_vllm_idx(group))
            if not block_ids:
                raise ValueError(
                    f"PD hybrid transfer for req {req_id}: no block "
                    f"ids for attention group {group_idx}"
                )
            attn_specs.append(
                (group, block_ids, self.npu_connectors[group_idx])
            )
        rec_spec = (None, None, 0)
        if rec_group is not None:
            rec_idx = _vllm_idx(rec_group)
            tpb_list = getattr(self, "_group_tpb", None) or []
            rec_tpb = (
                tpb_list[rec_idx]
                if 0 <= rec_idx < len(tpb_list)
                else 0
            )
            if rec_tpb <= 0:
                raise ValueError(
                    "PD hybrid transfer for req "
                    f"{req_id}: tokens-per-block for the recurrent "
                    "group is unavailable "
                    f"({tpb_list}); refusing to index its block "
                    "table with the attention block size"
                )
            rec_spec = (rec_group, ids.get(rec_idx), rec_tpb)
        return attn_specs, rec_spec

    @staticmethod
    def _group_slot_mapping(block_ids, block_size: int, total: int):
        """Attention slot mapping over ``range(total)`` for one group."""
        slots = [
            block_ids[pos // block_size] * block_size + pos % block_size
            for pos in range(total)
        ]
        slot_mapping = torch.tensor(slots, dtype=torch.long)
        try:
            slot_mapping = slot_mapping.to("npu", non_blocking=True)
        except Exception:
            pass
        return slot_mapping

    def _group_tensor_view(self, obj, base: int, group, shape):
        """Contiguous ``shape`` view of a combined object's group slice."""
        nbytes = shape.numel() * group.dtype.itemsize
        return (
            obj.raw_data[base : base + nbytes]
            .view(group.dtype)
            .view(shape)
        )

    def _gather_multi_attn(
        self,
        objs: list,
        starts: list,
        ends: list,
        kvcaches,
        attn_specs,
        block_size: int,
        total_end: int,
    ) -> None:
        """Gather every attention group into its combined-object slice.

        Multi-attention-group models (e.g. DeepSeek V4: dense-MLA
        layers and DSA layers with different flat widths) cannot ride
        one rectangular object, so each group runs its own kernel
        launch into its raw_data slice; the group's NPU-connector
        instance owns that group's pointer table.
        """
        if not objs:
            return
        token_dim = self.fmt.token_dim() if self.fmt is not None else 2
        slot_maps = [
            self._group_slot_mapping(ids, block_size, total_end)
            for _group, ids, _v2 in attn_specs
        ]
        store_stream = self.npu_connector.store_stream
        with torch.npu.stream(store_stream):
            for obj, s, e in zip(objs, starts, ends, strict=False):
                width = self.chunk_size if e - s >= self.chunk_size else e - s
                base = 0
                for (group, _ids, v2), slot_map in zip(
                    attn_specs, slot_maps, strict=False
                ):
                    gshape = list(group.shape)
                    gshape[token_dim] = width
                    view = self._group_tensor_view(
                        obj, base, group, torch.Size(gshape)
                    )
                    v2.from_gpu(
                        _ObjTensorView(obj.metadata, view),
                        s,
                        e,
                        kvcaches=[kvcaches[i] for i in group.layer_indices],
                        slot_mapping=slot_map,
                        no_sync=True,
                    )
                    base += gshape.numel() * group.dtype.itemsize
            store_stream.synchronize()

    def _scatter_multi_attn(
        self,
        objs: list,
        starts: list,
        ends: list,
        kvcaches,
        attn_specs,
        block_size: int,
        total_end: int,
    ) -> None:
        """Scatter every attention group from its combined-object slice
        into the paged pool -- the landing mirror of
        ``_gather_multi_attn``."""
        if not objs:
            return
        token_dim = self.fmt.token_dim() if self.fmt is not None else 2
        slot_maps = [
            self._group_slot_mapping(ids, block_size, total_end)
            for _group, ids, _v2 in attn_specs
        ]
        for obj, s, e in zip(objs, starts, ends, strict=False):
            width = self.chunk_size if e - s >= self.chunk_size else e - s
            base = 0
            for (group, _ids, v2), slot_map in zip(
                attn_specs, slot_maps, strict=False
            ):
                gshape = list(group.shape)
                gshape[token_dim] = width
                view = self._group_tensor_view(
                    obj, base, group, torch.Size(gshape)
                )
                v2.to_gpu(
                    _ObjTensorView(obj.metadata, view),
                    s,
                    e,
                    kvcaches=[kvcaches[i] for i in group.layer_indices],
                    slot_mapping=slot_map,
                )
                base += gshape.numel() * group.dtype.itemsize

    def _gather_state_pages(
        self,
        objs: list,
        ends: list,
        kvcaches,
        rec_group,
        rec_block_ids,
        rec_tpb: int,
    ) -> None:
        """Copy the LAST boundary's recurrent state page into the
        combined object's tail slice, after the attention bytes.

        The page holds the runner's live state after the block that
        covers the chunk's last token (align mode), so the source
        block index is ``(end - 1) // rec_tpb`` -- the recurrent
        group's OWN tokens-per-block, never the attention
        block size. Bytes are opaque -- no rotary or
        positional processing may touch them.
        """
        if not rec_block_ids:
            raise ValueError(
                "PD hybrid send: no recurrent block ids on a hybrid "
                "instruction"
            )
        if rec_tpb <= 0:
            raise ValueError(
                "PD hybrid send: recurrent tokens-per-block is "
                "required to index the state block table"
            )
        layer_views = [
            flat_state_page_view(kvcaches[i], rec_group.page_size_bytes)
            for i in rec_group.layer_indices
        ]
        region = rec_group.page_size_bytes
        for views in layer_views:
            got = sum(nbytes for _view, nbytes in views)
            if got != region:
                raise ValueError(
                    f"state region drift: transfer views hold {got} "
                    f"bytes but the geometry derived {region}"
                )
        store_stream = self.npu_connector.store_stream
        with torch.npu.stream(store_stream):
            for obj, end in zip(objs, ends, strict=False):
                blk = rec_block_ids[(end - 1) // rec_tpb]
                # Attention region = everything before the state
                # regions, valid for any number of attention groups.
                base = obj.raw_data.numel() - len(layer_views) * region
                for views in layer_views:
                    for view, nbytes in views:
                        obj.raw_data[base : base + nbytes].copy_(view[blk])
                        base += nbytes
            store_stream.synchronize()

    def received_prefix_tokens(self, token_ids: list) -> int:
        """Chunk-aligned prefix length of ``token_ids`` whose KV has
        already arrived in the receiver buffer."""
        if self.backend is None or self.token_db is None:
            return 0
        total = 0
        for start, end, key in self.token_db.process_tokens(tokens=token_ids):
            if not self.backend.contains(key):
                break
            total = end
        return total

    def expected_prefix_tokens(self, num_tokens: int) -> int:
        """Prefix length the receiver expects once every sent chunk of a
        ``num_tokens`` prompt has arrived."""
        if self.save_unfull_chunk:
            return num_tokens
        return num_tokens // self.chunk_size * self.chunk_size

    def drain_arrived_keys(self) -> list:
        """String forms of chunk keys newly present since the last call.

        Content-addressed, so the scheduler can map them onto waiting
        requests without the worker knowing about those requests. The
        reported set tracks what is CURRENTLY live in the receive
        buffer: chunks released after landing (see ``execute_pd_load``)
        surface through ``drain_removed_keys`` so arrival walks never
        trust a freed staging copy.
        """
        if self.backend is None:
            return []
        current = {_key_str(k) for k in self.backend.data.keys()}
        new = current - self._reported_keys
        self._removed_pending |= self._reported_keys - current
        self._reported_keys = current
        return sorted(new)

    def drain_removed_keys(self) -> list:
        """String forms of chunk keys released since the last call."""
        removed = sorted(self._removed_pending)
        self._removed_pending = set()
        return removed

    def execute_pd_load(self, instr: PDLoadInstruction, kvcaches: dict):
        """Copy arrived PD chunks in [instr.start, instr.end) from the
        receiver buffer into vLLM's paged pool (D2D).

        Chunks whose key is missing (e.g. evicted after the report)
        are not loaded; the block ids covering them are returned so the
        connector can surface load errors and vLLM recomputes them.

        Returns ``(failed_blocks, landed_end)`` where ``landed_end`` is
        the end of the leading run of chunks that landed successfully
        (starting at ``instr.start``). Store-through persists exactly
        ``[0, landed_end)`` -- a gap must stop the storable prefix even
        when chunks beyond it load fine, or blocks holding unloaded
        (garbage) data would be persisted to L1.
        """
        if self.backend is None or self.token_db is None:
            logger.error(
                "PD engine not assembled; dropping load for %s",
                instr.request_id,
            )
            return list(instr.block_ids), instr.start
        attn_specs, (rec_group, rec_block_ids, rec_tpb) = (
            self._resolve_group_layout(
                instr.request_id, instr.group_block_ids
            )
        )
        multi_attn = len(attn_specs) > 1
        keys: list = []
        starts: list = []
        ends: list = []
        for start, end, key in self.token_db.process_tokens(
            tokens=instr.token_ids
        ):
            if start >= instr.end:
                break
            if end <= instr.start:
                continue
            keys.append(key)
            starts.append(max(start, instr.start))
            ends.append(min(end, instr.end))
        objs: list = []
        copy_starts: list = []
        copy_ends: list = []
        landed_keys: list = []
        failed_blocks: set = set()
        landed_end = instr.start
        for key, s, e in zip(keys, starts, ends, strict=False):
            obj = self.backend._lookup(key, pin=True)
            if obj is None:
                logger.warning(
                    "PD load: chunk [%d,%d) of req %s missing at load "
                    "time; vLLM will recompute it",
                    s,
                    e,
                    instr.request_id,
                )
                first = max(s, instr.start) // instr.block_size
                last = (min(e, instr.end) - 1) // instr.block_size
                for bi in range(first, last + 1):
                    if 0 <= bi < len(instr.block_ids):
                        failed_blocks.add(instr.block_ids[bi])
                continue
            if s == landed_end:
                landed_end = e
            objs.append(obj)
            landed_keys.append(key)
            copy_starts.append(s)
            copy_ends.append(e)
        if (
            objs
            and rec_group is not None
            and rec_tpb > 0
            and instr.null_block_id is not None
            and landed_end == instr.end
        ):
            # With the range fully landed, the
            # restore-point state slot must not be the shared
            # null block -- landing there would silently lose the
            # state (the runner would decode from zero state). No
            # partial trust: fail the whole instruction closed so
            # vLLM recomputes the range and regenerates the state.
            restore_blk = rec_block_ids[(instr.end - 1) // rec_tpb]
            if restore_blk == instr.null_block_id:
                for obj in objs:
                    obj.ref_count_down()
                objs.clear()
                landed_keys.clear()
                copy_starts.clear()
                copy_ends.clear()
                first = instr.start // instr.block_size
                last = (instr.end - 1) // instr.block_size
                for bi in range(first, last + 1):
                    if 0 <= bi < len(instr.block_ids):
                        failed_blocks.add(instr.block_ids[bi])
                landed_end = instr.start
                logger.warning(
                    "PD hybrid load: req %s restore-point state "
                    "slot is the null block; failing the whole "
                    "range [%d,%d) so vLLM recomputes and "
                    "regenerates state",
                    instr.request_id,
                    instr.start,
                    instr.end,
                )
        if objs:
            if multi_attn:
                self._scatter_multi_attn(
                    objs, copy_starts, copy_ends, kvcaches, attn_specs,
                    instr.block_size, instr.end,
                )
            else:
                slots = []
                for pos in range(instr.end):
                    slots.append(
                        instr.block_ids[pos // instr.block_size]
                        * instr.block_size
                        + pos % instr.block_size
                    )
                slot_mapping = torch.tensor(slots, dtype=torch.long)
                try:
                    slot_mapping = slot_mapping.to("npu", non_blocking=True)
                except Exception:
                    pass
                scatter_kvcaches = kvcaches
                if rec_group is not None:
                    # The NPU connector's pointer table is built from
                    # attention entries only; recurrent pools are
                    # scattered below as opaque page bytes.
                    scatter_kvcaches = [
                        kvcaches[i] for i in attn_specs[0][0].layer_indices
                    ]
                result = self.npu_connector.batched_to_gpu(
                    objs,
                    copy_starts,
                    copy_ends,
                    kvcaches=scatter_kvcaches,
                    slot_mapping=slot_mapping,
                )
                if isinstance(result, float):
                    # Timing-only logging: `result` is the NPU
                    # connector's timing return (float seconds),
                    # not an iterable to drain.
                    logger.debug(
                        "PD D2D load for req %s: %d chunks in %.3fs",
                        instr.request_id,
                        len(objs),
                        result,
                    )
            if rec_group is not None and rec_tpb > 0:
                if landed_end == instr.end:
                    # Only the instruction's last boundary carries
                    # a sender-fresh state page; with the
                    # full range landed contiguously that boundary
                    # IS the restore point.
                    self._scatter_state_pages(
                        objs[-1:],
                        copy_ends[-1:],
                        kvcaches,
                        rec_group,
                        rec_block_ids,
                        rec_tpb,
                    )
                else:
                    # A gap means vLLM recomputes the remainder; its
                    # native hybrid recompute regenerates the state,
                    # and scattering a stale or uninitialized page
                    # from a non-tail boundary would poison it.
                    logger.info(
                        "PD hybrid load: req %s landed=[%d,%d) of "
                        "[%d,%d); state scatter suppressed "
                        "(recompute regenerates state beyond the "
                        "gap)",
                        instr.request_id,
                        landed_end,
                        instr.end,
                        instr.start,
                        instr.end,
                    )
            try:
                torch.npu.synchronize()
            except Exception:
                pass
            for obj in objs:
                obj.ref_count_down()
            # The staging copies of every chunk that landed are
            # redundant now: the paged pool owns the KV, APC covers the
            # landed range, and store-through persists it to L1 (whose
            # alloc-time oracle then skips re-transfers). Freeing the
            # pages keeps the receiver buffer a bounded staging area
            # instead of a monotonically growing store; the removal is
            # reported to the scheduler so arrival walks never trust a
            # freed copy.
            for key in landed_keys:
                self.backend.release(key)
        logger.info(
            "PD LOAD req=%s landed=[%d,%d) landed_tokens=%d "
            "chunks_loaded=%d chunks_failed=%d",
            instr.request_id,
            instr.start,
            landed_end,
            landed_end - instr.start,
            len(objs),
            len(failed_blocks),
        )
        return sorted(failed_blocks), landed_end

    def _scatter_state_pages(
        self,
        objs: list,
        ends: list,
        kvcaches,
        rec_group,
        rec_block_ids,
        rec_tpb: int,
    ) -> None:
        """Copy the LAST boundary's recurrent state page from the
        combined object's tail slice into the mamba pool slot
        (opaque bytes).

        Mirrors the sender's ``_gather_state_pages``: the page holds
        the state after the block covering the chunk's last token,
        so the destination block index is
        ``(end - 1) // rec_tpb`` -- the recurrent group's OWN
        tokens-per-block.
        """
        if not rec_block_ids:
            raise ValueError(
                "PD hybrid load: no recurrent block ids on a hybrid "
                "instruction"
            )
        if rec_tpb <= 0:
            raise ValueError(
                "PD hybrid load: recurrent tokens-per-block is "
                "required to index the state block table"
            )
        layer_views = [
            flat_state_page_view(kvcaches[i], rec_group.page_size_bytes)
            for i in rec_group.layer_indices
        ]
        region = rec_group.page_size_bytes
        for views in layer_views:
            got = sum(nbytes for _view, nbytes in views)
            if got != region:
                raise ValueError(
                    f"state region drift: transfer views hold {got} "
                    f"bytes but the geometry derived {region}"
                )
        for obj, end in zip(objs, ends, strict=False):
            blk = rec_block_ids[(end - 1) // rec_tpb]
            # Attention region = everything before the state
            # regions, valid for any number of attention groups.
            base = obj.raw_data.numel() - len(layer_views) * region
            for views in layer_views:
                for view, nbytes in views:
                    view[blk].copy_(obj.raw_data[base : base + nbytes])
                    base += nbytes

    def attach_l1_oracle(self, oracle: Optional["L1QueryOracle"]) -> None:
        """Inject the L1 residency oracle (receiver only).

        Called from the connector's ``register_kv_caches`` once the MP
        worker adapter exists; the oracle is forwarded to the assembled
        backend (or kept pending until ``assemble`` runs).
        """
        self._l1_oracle = oracle
        if self.backend is not None:
            self.backend.l1_oracle = oracle

    def close(self) -> None:
        """Best-effort teardown of the assembled backend."""
        oracle = getattr(self, "_l1_oracle", None)
        if oracle is not None:
            oracle.close()
        backend = self.backend
        if backend is None:
            return
        try:
            backend.running = False
            for sock in getattr(backend, "side_channels", []) or []:
                try:
                    sock.close()
                except Exception:
                    pass
            for thread in getattr(backend, "running_threads", []) or []:
                thread.join(timeout=2.0)
            channel = getattr(backend, "transfer_channel", None)
            channel_close = getattr(channel, "close", None)
            if channel_close is not None:
                channel_close()
        except Exception:
            _pd_logger.exception("PD engine close failed")
