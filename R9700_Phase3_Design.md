# Phase 3 | Persistent SSD KV storage manager

**Design review · 17 December 2026 · One Radeon AI PRO R9700 · One local NVMe SSD · TP1**

Keep vLLM in charge of prompt matching and GPU block ownership. Give one native storage manager exclusive ownership of a persistent SSD index, allocator and metadata journal. Let the GPU worker move aligned payloads through hipFile. CPU threads handle submission, file synchronization and metadata. The first release supports one writer, one homogeneous full-attention layout per pool and exact prefix reuse. Recurrent state needs a separate checkpoint format.

The governing rule is simple. **A key becomes readable only after its bytes and mapping are durable. A slot becomes reusable only after its old mapping is durably removed and all I/O has retired.**

## 1. Ownership and data flow

```mermaid
flowchart TD
    R["vLLM scheduler"] -->|"lookup and reserve"| M["SSD manager"]
    M --> I["Native RAM index"]
    M --> A["Segment allocator"]
    M -->|"durable changes"| J["Journal and snapshot writer"]
    M -->|"slot descriptors"| R
    R -->|"transfer jobs"| W["GPU worker"]
    W -->|"completion and digest"| M
    W -->|"register and submit"| F["hipFile"]
    F -->|"direct I/O"| S["NVMe segments"]
    S <-->|"PCIe peer DMA"| G["R9700 VRAM"]
    J -->|"metadata only"| S
```

- **Scheduler process.** Own the lookup table, child links, pins, policy queues and reservations. Hold a short manager lock for state changes. I/O and sync work runs outside the lock. A single sequencer orders durable changes. Use a dedicated process lock per pool and prevent old workers from retaining write authority after restart.
- **Worker process.** Own GPU addresses, HIP events, hipFile handles and a bounded queue. Start with eight registered transfer buffers, 28 MiB for the example. GPU kernels gather, validate and scatter as needed. Keep at least two buffers available for loads. For contiguous compatible layouts, evaluate direct placement after validating correctness.
- **Completion channel.** The vLLM transfer result reports success or failure. Use a separate bounded local completion ring for each store's payload digest and flush acknowledgment. Join on a manager-issued reservation ID carried by the load/store specification. The manager must receive both the successful transfer result and the matching durable-data receipt before committing the mapping. Never send a KV payload through this channel.
- **Failure boundary.** A failed optional cache store is disposable. A failed load must block use of unverified pages. A job whose DMA lifetime is uncertain fences its destination, source, buffers and SSD slot until positively drained. A new process epoch rejects stale messages but cannot stop an outstanding DMA transaction.

## 2. Size the pool in bytes

The worked example uses Qwen2.5-7B BF16, 28 full-attention layers, 4 KV heads and head dimension 128. Each token uses 2 × 28 × 4 × 128 × 2 = 57,344 bytes. Measure the actual per-group tensor sizes, alignment and padding at startup. An incompatible layout gets a new pool identity.

| Parameter | Selected value | Reason |
|---|---:|---|
| vLLM GPU page | 16 tokens | Preserve fine-grained GPU scheduling |
| SSD record | 64 tokens | Four GPU pages across all layers of the group |
| Record stride | 3,670,016 B = 3.5 MiB | Multiple of 4 KiB for this layout |
| Slots per segment | 1,024 | 128-byte occupancy bitmap |
| Full segment | 3.5 GiB | Large contiguous file with bounded offset arithmetic |
| Configured payload ceiling | 100,000,000,000,000 B | Decimal 100 TB |
| Addressable slots | 27,247,837 | Floor of byte cap divided by stride |
| Segment files at full allocation | 26,610 | 26,609 full files plus 221 slots in the last file |
| High watermark | 25,885,445 slots | 95 TB, including reserved or retiring slots |
| Low watermark | 24,523,053 slots | 90 TB, target after background eviction |
| History at the high watermark | 1,656,668,480 tokens | 50,557 independent 32,768-token equivalents |

**Physical capacity matters.** Calculate the effective pool budget before applying the watermarks. Use the smaller of the requested payload ceiling and the filesystem quota remaining after weights, other tenants, metadata, two concurrent snapshots, journal rollover and operating reserve. Account separately for available filesystem blocks and already allocated extents. For a 100 TB nominal device with 2 TB reserved, a 98 TB pool reaches its 95% target at 93.1 TB. A 100 TB live target at 95% needs at least 105.27 TB of payload allowance plus reserves.

**Scaling rule.** For a new model, set the stride to the aligned sum of actual bytes per physical KV record. At 16 KiB per token, 64-token records produce about 95.4 million slots at 100 TB. The RAM estimate below must be recalculated. Select a larger record if the index budget or I/O rate warrants it.

## 3. Segmented allocation

Use a private root per immutable pool, with a lock, a checksummed CURRENT manifest, immutable snapshots, numbered WAL files and sharded segment directories. Preallocate the next few segments off the scheduling path. Avoid materializing the full 100 TB at startup. Headerless payload files keep slot offsets aligned. The manifest records the format, pool UUID, block geometry, model fingerprint, hash format and logical capacity.

```python
stride = round_up(measured_record_bytes, direct_io_alignment)
slot_count = budget_bytes // stride
assert 0 <= slot_id < slot_count
segment_id, local_slot = divmod(slot_id, 1024)
offset_bytes = local_slot * stride
segment_slots = min(1024, slot_count - 1024 * segment_id)
```

Use checked 64-bit arithmetic for bytes, slot IDs, segment IDs, generations and LSNs. Slot 1,024 is the first record of segment 1. Slot 27,247,836 is local slot 220 of segment 26,609. Its offset is 807,403,520 bytes.

**Selection.** Prefer adjacent free runs for the same prefix, then holes in partially occupied segments, then a new segment. Maintain free and reserved bitmaps plus summaries of segments by largest available run. Keep registration and descriptor caches bounded. Coalesce adjacent read extents only within alignment and buffer limits. A cache hit is valid regardless of physical adjacency.

**Reclamation.** A free slot can be reused in place immediately after its deletion is durable and its references have drained. Prefer this over moving healthy records. Under physical space pressure, retire an empty segment, wait for all open operations and handle references, deregister and close handles, unlink the file and sync its directory. Partial segments can keep their holes for later reuse. Track logical free bytes and physically returned bytes independently. Avoid online compaction in version one.

```mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Reserved : claim new generation
    Reserved --> Writing : submit GPU data
    Writing --> Pending : payload synced
    Pending --> Live : PUT synced
    Live --> Retiring : cold leaf with no pins
    Retiring --> Free : DELETE synced
    Writing --> Free : aborted and drained
    Writing --> Quarantine : drain uncertain
    Quarantine --> Free : confirmed safe and unmapped
```

If metadata sync fails, stop modifying the pool and reopen through recovery. A pending operation with ambiguous commit status must never be recycled on the assumption that it failed.

## 4. Index and prefix identity

Form a 256-bit digest over a canonical, length-delimited tenant namespace, pool identity and the complete vLLM OffloadKey. Preserve the engine's causal token-chain hash and group identifier. Include model and adapter revisions, tokenizer and template versions, positional settings, dtype, layout and parallel geometry in the pool identity. Apply the same server-controlled trust-domain salt to the GPU prefix cache. Session IDs can inform admission without preventing legitimate within-tenant reuse.

Use the request's ordered key positions to identify the immediate predecessor in the same group. A hash does not reveal its parent. Persist the parent slot and generation. For the first release every admitted non-root record must have a committed parent or a parent in the same atomic batch. Earlier in-flight parents hold their descendants pending until they commit. Cancelling a parent discards its dependent fills. Hold child reservations against the parent before allowing eviction.

| Native component | Layout | Full 100 TB example |
|---|---|---:|
| Hash table | 64 B per bucket, 75% maximum load | 2.165 GiB |
| Per-slot reverse map | 8 B bucket, 8 B parent, 4 B pins, 4 B children | 0.609 GiB |
| Payload integrity | 16 B content tag per slot | 0.406 GiB |
| Policy queues | Two 64-bit intrusive list links per slot | 0.406 GiB |
| **Subtotal** | Excludes temporary and service memory | **3.587 GiB** |

The 64-byte bucket can hold a 32-byte key, 8-byte slot, 8-byte generation and four 32-bit fields for tenant, access, expiry and policy state. A parent cannot be freed while its child is live, so a live parent generation can be read from the parent bucket. The snapshot stores both values to validate recovery. Use stable slot IDs across steps because hash-table deletion can move entries.

The earlier 2.78 GiB CPU measurement covered the table and reverse map only. Start with a 6 GiB service RAM target and measure peak usage under snapshot rotation and concurrency. The earlier benchmark did not measure these operations. Keep key admission history bounded and avoid one Python object per record.

## 5. Store, load and WAL ordering

Use one metadata write-ahead log (WAL) per pool. The journal contains mappings and deletion records. The 3.5 MiB payload is written once to its final slot. Avoid duplicating payloads in the WAL.

### Store transaction

1. Deduplicate the complete key against live and in-flight records. Reject an incomplete or unaccepted speculative block. Claim a free slot and a fresh generation. Account for the reserved bytes and protect the parent.
2. Wait for the producer event. Gather into a registered GPU buffer. Compute a 128-bit tag over the pool UUID, key, slot, generation and stored bytes. Use a keyed integrity scheme if protection against malicious storage changes is required.
3. Submit the aligned hipFile write at the calculated offset. Check the exact byte count. Release GPU sources only after their last use. Sync touched segment files and the directory of newly created files. An I/O completion alone is insufficient for durability.
4. Return the digest and data-durable receipt. Sequence accepted changes in a checksummed WAL batch, with parents before children. Flush the WAL. Publish all mappings in the committed batch under the manager lock and emit stored events only then.
5. Start with a 2 ms or 32-record group-commit threshold, whichever comes first. Treat these as tuning parameters. Reserve generations in durably recorded ranges, for example one million IDs at a time. Skip unused IDs after a crash. Every worker descriptor also includes a boot epoch and a reservation ID.

### Load transaction

1. Extend the GPU hit only through complete matching SSD records. A VRAM hit can end inside an SSD record. In that case populate only the missing GPU pages. Stop at the first gap.
2. Atomically revalidate the chosen mappings and acquire provisional pins. If any member fails, decline the set or let vLLM retry a shorter prefix. A scheduling probe alone does not count as reuse.
3. Transfer pins to the submitted job. Read into VRAM. Verify generation, exact length and payload tag before making the destination visible. Order compute after final scatter and verification. Promote policy state only after successful demand loads.
4. On a bad record, quarantine the affected branch and suppress all dependent hits. Recompute from the last safe prefix where the connector supports it, or fail that request safely. Retire invalid descendants from leaves upward. Never release an in-flight pin solely because a request has ended.

### Delete before slot reuse

Mark a leaf RETIRING under the lock, preventing new hits. Verify zero readers, load plans, writers and committed or pending children. Append a conditional DELETE containing the old key, slot and generation, then sync the WAL. Remove the index entry, decrement its parent and return the slot to the free bitmap. The next mapping uses a new generation. Batch large eviction runs outside the scheduler.

**Why this ordering matters.** Suppose slot 42 contains A at generation 7. If B overwrites the slot before A's deletion is durable, a crash could recover A's mapping over B's data. The deletion barrier prevents that sequence. The integrity tag provides a second check.

## 6. Journal recovery and checkpoints

Each WAL batch has a framed header, sequential log number (LSN), pool UUID, length, count, checksummed operations and a commit trailer covering the whole batch. Validate lengths against a hard maximum before allocation. Store PUT, DELETE, allocation-range and namespace-revocation operations. Never log ordinary recency touches synchronously. Losing recent policy updates can affect performance without changing which bytes are valid.

**Checkpoint without pausing inference.** Rotate the active WAL at a committed LSN. Create a durable new continuation log and ensure recovery can find it before acknowledging any changes in it. One option is an ordered, gap-checked log sequence anchored at the manifest's replay start, with predecessor identifiers linking successive files. Keep serving from the live index while a background task merges the old slot-sorted snapshot with the sealed log through the cut. Sort changes by slot and LSN in bounded batches. Preserve the sequence of conditional deletes and puts for each slot. Store the generation high watermark and tenant revocations too.

A sample 96-byte snapshot row contains a 32-byte key, four 64-bit fields for slot, generation, parent slot and parent generation, a 16-byte tag and four 32-bit policy fields. At 95 TB this is about 2.31 GiB of snapshot data. Use checksummed pages, a footer and a manifest digest. Start with a checkpoint every 1 GiB of WAL or 30 minutes with dirty metadata, then tune for measured recovery cost and drive wear. Reserve enough space for the previous and next snapshots plus log retention.

1. Sync the new snapshot and its directory. Write and sync a temporary CURRENT manifest. Atomically rename it and sync the parent directory. Only then retire covered WAL files and the superseded snapshot.
2. On restart, obtain exclusive ownership and fence prior workers. Verify the pool identity, manifest, snapshot and complete log succession. Refuse incompatible model layouts and revoked namespaces.
3. Rebuild mappings from the snapshot. Replay complete committed batches in LSN order. Handle duplicates idempotently by matching the full mapping generation. A partial final write can be truncated at the last valid boundary. For a checksum failure in a complete frame, sequence gap or missing required log, quarantine the pool. Start a fresh namespace or rebuild only from a verified checkpoint with its entire log chain.
4. Validate unique keys, slot bounds, parent generations and acyclic links. Rebuild child counts, segment maps and policy queues. Clear transient pins only after establishing that the old workers cannot access the storage. Check segment existence and lengths. Verify payloads lazily on first read. Recovery reads metadata and file attributes, avoiding a 100 TB payload scan.

| Failure point in the slot 42 example | Safe recovered result |
|---|---|
| DELETE for A has an incomplete final frame | A remains valid because B was forbidden to overwrite |
| DELETE is durable, B has no complete PUT | Empty slot, regardless of B's physical bytes |
| A complete PUT for B survived the crash | B is eligible after identity and byte verification |
| New snapshot exists, manifest still points to the old one | Old snapshot and retained log chain |
| New manifest is durable, old files remain | New snapshot and its required log suffix |
| Corruption makes the log history uncertain | Quarantine, never guess from an older snapshot |

## 7. Admission and eviction

### Admission

The goal is to save future prefill work per SSD byte written. Make the following initial defaults configurable and evaluate them on trace replay.

| Input | Initial policy |
|---|---|
| Stable authenticated conversation or reusable project | Store full prompt and accepted decode records on first use within tenant limits |
| Anonymous or likely one-off long request | Keep the first 32 records, or 2,048 tokens, on first reference |
| Remaining anonymous records | Require observation in another request within a bounded recent-key history. Observe the full offered tail even on the first rejection |
| Duplicate live or pending key | Coalesce, with no second payload write |
| Missing ancestor | Backfill available parents in order or defer the suffix. Never publish an unreachable tail |
| Oversized backlog, write budget exhausted or all victims pinned | Drop or defer optional fills. Prioritize foreground loads and required weight reads |

Use a per-tenant quota and a global write token bucket. Supply tenant identity from the authenticated server. Avoid letting a client set its own priority through an arbitrary session ID. An initial example budget of 20 decimal TB/day allows 231.5 MB/s on average, or about 4,037 new 56 KiB tokens/s, before metadata, device write amplification or other traffic. Set the real budget from drive endurance, workload and measured bytes.

For a one-off 16,384-token prompt the initial 2,048-token allowance writes 112 MiB instead of 896 MiB, saving 87.5% of first-use writes. A returning anonymous request may recompute its long tail once while it earns admission. Start trusted multi-turn workloads with full first-use admission to avoid that cost.

### Eviction

Use two recency queues of **eligible leaves** per tenant, probationary and protected. New records enter probation. Successful demand reuse promotes a record. Bound protected occupancy initially at 70% of the high watermark. Demote the coldest entries above that share. Retain access and protection state for internal nodes so a newly exposed leaf can rejoin the appropriate queue. Remove candidates temporarily when pinned or when a child is reserved. Update the affected slots only. Avoid scanning every key when a slot is needed.

1. Charge reserved, writing, pending, live, retiring and quarantined slots against the limit. At 95%, begin paced background reclamation toward 90%. Keep a separate emergency free-space floor for metadata. Quarantine bytes remain charged until released safely.
2. Prefer expired and revoked branches, over-quota tenants, cold probationary leaves, then cold protected leaves. Do not evict a current request's ancestor to admit its own suffix. If the only candidates are pinned or protected by descendants, stop new stores and let reads finish.
3. Expiry immediately forbids new plans. For a parent with descendants, block the whole affected subtree, then retire from the leaves. Use a reverse adjacency structure or a bounded background scan to identify descendants. Logical invalidation does not securely erase media.
4. At the worked scale a full 95-to-90 TB cycle retires 1,362,392 records. That is a logical 5 TB of capacity. No 5 TB copy is necessary. At 128 bytes per deletion, the log traffic is about 166.3 MiB plus framing. Throttle reclamation by measured foreground latency and maintain a small pool of already durable free slots.

```mermaid
flowchart TD
    A["System prompt · 1"] --> B["Shared repository · 2"]
    B --> C["Session A · 3"]
    B --> D["Session B · 5"]
    C --> E["Old answer · 4"]
    D --> F["Active answer · 6"]
    B --> G["New session · 7"]
```

If 6 is pinned, candidates are 4 and 7. Evict cold 4, which exposes 3 as a new candidate. Evicting 3 later preserves the shared first 128 tokens and the complete paths to 6 and 7. Deleting 2 first would make both paths unusable to a cold GPU.

## 8. vLLM integration contract

This design targets the source snapshot [vLLM c1d88225](https://github.com/vllm-project/vllm/tree/c1d882256da45fbfd96e56129f7c23c33e7511f7/vllm/v1/kv_offload). Pin the deployed version. Use an external OffloadingSpec with its own manager and worker. The built-in FS manager's bounded lookup index does not reclaim files. A worker-only replacement cannot implement the lifetime and admission rules above.

| Hook | Behavior |
|---|---|
| `get_manager` and `get_worker` | Initialize the native index and worker, validate layout and direct-I/O support, advertise `KVCacheAccess.REGISTERS` for the reviewed hipFile allocation constraints |
| `on_new_request` | Select `OffloadPolicy.REQUEST_LEVEL` for full attention when earlier GPU hits must be offered for SSD backfill. Deduplicate before copying bytes |
| `lookup` | Return HIT for published, valid mappings. Initially treat pending writes as misses to avoid a scheduler wait on journal I/O |
| `commit_hits` | Acquire all requested provisional pins or none. A repeated plan replaces prior provisional ownership. An empty set releases the plan. Report disk as the hit source |
| `prepare_load` and `on_schedule_end` | Convert provisional pins to I/O pins without an unprotected gap. Release unused plans absent from `live_plan_req_ids` |
| `prepare_store` | Use `get_offload_key_position` and `get_prefix_keys` for parent order. Return only chosen keys and descriptors. A policy skip returns an empty output. Reserve `keys_to_retry` for a valid capacity-limited suffix per group |
| `submit_load`, `submit_store`, `get_finished` | Run asynchronous transfer jobs. Correlate worker receipts with generation-tagged tokens. Start with expedited same-step loads disabled |
| `on_step_end` | Drain transfer and journal completions. Release safe I/O pins, retain pending slot reservations, publish committed stores and signal pending work until callbacks finish |
| `on_request_finished`, reset and shutdown | Release unscheduled reservations. Preserve ownership for submitted jobs. Fence writes and drain DMA before a destructive reset. A process restart reopens the persistent cache |

The JSON below illustrates a **future plugin**. The Python model in the kit does not register these classes. Validate the custom keys through the spec and keep the existing prefix-cache and deterministic hash flags.

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "SSDOffloadingSpec",
    "spec_module_path": "ssd_kv.spec",
    "root_dir": "/mnt/nvme/kv",
    "capacity_bytes": 100000000000000,
    "block_size": 64,
    "segment_slots": 1024,
    "high_watermark": 0.95,
    "low_watermark": 0.90,
    "anonymous_first_records": 32,
    "protected_fraction": 0.70,
    "offload_prompt_only": false,
    "sync_load_budget_bytes": 0,
    "require_p2p": true
  }
}
```

## 9. What the reference code proves

The accompanying kit runs on Linux with Python 3.10 or later and no third-party packages. Execute `python3 -B -m unittest -v` from the extracted directory. Tests use private temporary directories. Production settings are fixed in this document only. The tests use smaller quotas to exercise repeated reuse.

| Covered by the executable reference | Production work remaining |
|---|---|
| Segmented files, checked slot arithmetic, a real 3.5 MiB record, sparse last-slot I/O | Native memory layout, bounded descriptor pool, preallocation, physical free-space monitor |
| Single writer, per-record checksummed journal, durable deletes and atomic manifest replacement | Group commit, concurrent log rotation, asynchronous snapshots, fencing previous GPU workers |
| Per-chain pins, generations, expiry, deduplication, first-use and second-use admission, cold-leaf eviction | Per-tenant scheduling, constant-time victim queues, sustained endurance controls |
| Process exits at seven boundaries, damaged WAL and snapshot rejection, payload mismatch detection | Power-cut testing, actual NVMe durability, HIP visibility, vLLM cancellation and full-volume soak |

The reference uses ordinary host file I/O, Python dictionaries, whole metadata snapshots, full SHA-256 payload tags and a linear victim search. It is an executable model of ordering and policy, not a production engine or a disk format to migrate. One namespace maps to a dedicated root. A damaged payload stops this reference instance. Production should quarantine the affected branch when safe. No hardware speed or 100 TB fill result is claimed.

**Bring-up sequence.** Start with a 64 GiB quota and a full-attention model. Run multiple capacity cycles, restarts and corruptions. Compare restored bytes, logits, time to first token and latency under shared weight reads. Then repeat at 1 TB and on the intended drive. Monitor effective cached tokens, hit length, read and write bytes, host staging, quota debt, pinned bytes, WAL sync p99, recovery time, metadata RSS, NVMe wear and device temperature. Require zero stale or cross-tenant restores, zero unexpected host fallback, and lower long-prefix time to first token before deployment.

## Source references

- [vLLM offloading specification, manager and worker contract](https://github.com/vllm-project/vllm/blob/c1d882256da45fbfd96e56129f7c23c33e7511f7/vllm/v1/kv_offload/base.py)
- [vLLM on-compute policy and prefix backfill](https://github.com/vllm-project/vllm/blob/c1d882256da45fbfd96e56129f7c23c33e7511f7/vllm/distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/on_compute.py)
- [vLLM request key positions](https://github.com/vllm-project/vllm/blob/c1d882256da45fbfd96e56129f7c23c33e7511f7/vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py)
- [vLLM direct filesystem manager](https://github.com/vllm-project/vllm/blob/c1d882256da45fbfd96e56129f7c23c33e7511f7/vllm/v1/kv_offload/fs/manager.py) and [AMD hipFile worker](https://github.com/vllm-project/vllm/blob/c1d882256da45fbfd96e56129f7c23c33e7511f7/vllm/v1/kv_offload/fs/hipfile/worker.py)
- [Linux fsync and fdatasync](https://man7.org/linux/man-pages/man2/fsync.2.html) and [allocation and hole punching](https://man7.org/linux/man-pages/man2/fallocate.2.html)
- [Qwen model configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json)
