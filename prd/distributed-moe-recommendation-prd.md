# Two-host MoE inference: recommendation and POC PRD

## Recommendation

**Start with contiguous layer partitioning across the two hosts, with local CPU/GPU expert caching on each host. Adapt an existing runtime; do not write a new inference engine.**

**First delivery target: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS on the existing hardware: Host A with 128 GiB RAM and two RTX 3090s; Host B with 64 GiB RAM and one RTX 3080 Ti; 2.5GbE. No hardware purchase is required to start.** IQ2 means this exact variant, not UD-Q2_K_XL.

Start with a pinned llama.cpp/Unsloth runtime that demonstrably supports this checkpoint, quantization, and local SSD Engram loading. Test its single-host baseline, then evaluate llama.cpp RPC for actual remote CPU/RAM ownership as well as remote GPU execution. Strata and ik_llama.cpp are conditional candidates: establish exact model support before benchmarking or extending them. Build a minimal remote-stage adapter only if an existing runtime cannot meet the goal. Use Python 3.12 for orchestration and transport initially, retaining native quantized kernels. Move only measured bottlenecks to Rust later.

**2026-12-16 runtime audit (supersedes the llama.cpp starting point):** the installed `llama-server` v9943 has no DeepSeek-V4.1/Engram support, so no llama.cpp RPC baseline is possible for this checkpoint. The runtime that demonstrably runs the pinned set is the local `strata-dsv41` 0.1.59 CUDA build (source: `/dd2/speedy`), which served this exact model at 240k context on tr4 on 2026-12-11 (33–38 tok/s decode; single-host source audit found no multi-host or remote-stage implementation). The minimal stage extension in §5 is therefore the expected primary path, not the fallback.

**Run the first POC on 2.5GbE. Do not buy 100GbE to rescue a design that streams expert weights over the network on every cache miss.** A coarse layer split can need remarkably little network bandwidth for single-user decode. Your older CPUs, local DDR4 bandwidth, cache hit rate, and local PCIe transfers may dominate instead.

This is a capacity project first. Splitting one sequential generation over two hosts does not automatically make it faster.

### What existing software gives us

- **Strata:** local multi-GPU layer splitting already exists, including manual split boundaries, device selection, and heterogeneous-card tuning. Its documented CPU paths include AVX2 and CPU expert execution. These are useful building blocks for this hardware. The reviewed documentation establishes local multi-GPU support, not a ready-to-use multi-host implementation. A source audit must establish whether a network extension already exists before developing one.[^1][^2]
- **llama.cpp RPC:** exposes remote ggml devices and is the quickest existing distributed baseline. Its own documentation labels it proof-of-concept, fragile, and insecure. Keep it on an isolated private network. Do not assume that exposing remote GPUs automatically pools remote host RAM exactly as required: inspect placement and resident memory.[^4]
- **ik_llama.cpp:** offers dynamic MoE expert caching and CPU participation on cache misses. Benchmark it as a local alternative, but do not assume its distributed support or model compatibility matches upstream without checking the pinned version.[^5]

Avoid starting with tensor-parallel collectives or distributed expert dispatch. They introduce frequent synchronization, heterogeneous-device balancing problems, and a harder debugging surface than this use case needs.

## 1. Your hardware and what it means

Observed hosts (measured 2026-12-16; supersedes the earlier 64 GB/1950X assumption for B):

| Configuration | Host RAM | GPU memory, nominal |
|---|---:|---:|
| Host A = `tr4`: 1950X 16c/32t, 2 × RTX 3090 (+1660 Ti display) | 125 GiB | 48 GB |
| Host B = `tr42`: 1920X 12c/24t, RTX 3080 Ti (+1650 display) | 31 GiB | 12 GB |
| Combined observed | 156 GiB | 60 GB |
| Host B possible upgrade | 128 GiB | 12–28 GB |

tr42's 1920X has ~25% less CPU compute than tr4's 1950X, and less than half the RAM this plan originally assumed — Host B is a capacity relief valve and a display-adjacent GPU slot, not a peer stage.

These are separate memory pools, not one allocation. GPU cache entries can duplicate weights already resident in RAM. File mappings, staging buffers, quantization metadata, KV/recurrent state, attention weights, scratch space, and the operating system also consume capacity. Never advertise the summed figure (156 GiB observed) as usable model capacity simply by adding RAM and VRAM.

### Hardware implications

**1950X:** AVX2 is available; AVX-512 is not. CPU expert inference is viable but must be measured on these CPUs. Benchmarks from modern CPUs or much faster memory are not transferable.

**Quad-channel DDR4:** at DDR4-2666, the arithmetic peak is about 85.3 GB/s per socket, before real-world losses. Actual clocks, DIMM population, NUMA placement, kernel efficiency, and concurrency matter. Run a memory-bandwidth test and a representative quantized expert benchmark on each host. Two hosts do not provide 170.6 GB/s to one operation or memory address space.

**NUMA:** first-generation Threadripper can expose nonuniform memory behavior. Record BIOS memory mode, inspect `numactl --hardware`, and compare pinned/local versus interleaved allocations. CPU affinity and first-touch placement can matter as much as thread count.

**PCIe:** X399/1950X is PCIe 3.0. The RTX 4060 Ti has an x8 interface, so it is limited here to PCIe 3.0 x8: roughly 7.88 GB/s theoretical payload capacity in each direction before practical overhead. That makes it more attractive as a resident expert cache or a small local stage than as a destination for continuous weight streaming.

**4060 Ti purchase:** first measure whether Host B is limited by expert misses, compute, or RAM capacity. The extra 16 GB can help, but the 3080 Ti is generally the stronger compute device. Test the 4060 Ti disabled and enabled; do not give it half the work merely because it is a second GPU. Allocate whole layers using measured service time and memory requirements.

**RAM purchase:** upgrading Host B to 128 GB is the safer capacity-oriented first upgrade if its current 64 GB forces disk activity or an awkward partition. It does not guarantee faster decode when the model already fits and GPU cache misses dominate.

**100G NIC:** verify the exact Dell/Mellanox part, firmware, Ethernet capability, link mode, and cable compatibility before buying. The short name CX455A is insufficient to establish these. Verify the motherboard's actual electrical lane layout with both GPUs and the NIC installed. A PCIe 3.0 x8 slot has a theoretical ceiling around 63 Gb/s before overhead; a full 100Gb/s link needs more host bandwidth. Plan for an electrically x16 slot, adequate airflow, and a compatible direct-attach cable or optics. Do not assume consumer GeForce GPUDirect RDMA works in this stack; pinned host staging is the baseline.

## 2. Fixed first target: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS

**Checkpoint pinned 2026-12-16 to the local set (amends the original 1214 UD-IQ2_XXS plan):** POC target is `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS` (IST-DAS 2.00 bpw) — 4 shards, 129 GB, at `/dd2/models/models/deepseek-v4.1-flash-IST-DAS-2.00bpw/` on tr4, SHA-256 recorded in each shard's `*.done` marker. The mandatory companions live in the sibling folder `deepseek-v4.1-flash-shared/`: `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (105.4 GB; Engram is `present=True`, layers [1,14] cannot run without it), `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (7.6 GB, spec decode — excluded from MVP runs), `mmproj-BF16.gguf` (0.9 GB). The Speedy pack (`/dd2/lmstudio/Models/packs/deepseek-v4.1-flash-ist-das-2.00bpw`) is a manifest only; its `tensors.txt` references the shared folder via the relative path `../deepseek-v4.1-flash-shared/`, so both hosts must keep that identical relative layout (tr42 mirror: `/mnt/models_sas_ssd/lmstudio/Models/`, copy in progress 2026-12-16). Do not mix 1017 and 1214 artifacts. The `strata-dsv41` engine whitelist (`strata_control/dsv41_sets.py`) accepts only IST-DAS 1.75/2.00/2.25 bpw and UD-Q8_K_XL sets, so the originally considered 1214 UD-IQ2_XXS (300.5 GB published sizing[^6]) would require engine changes and is deferred.

| Resource | Initial budget |
|---|---|
| Non-Engram weights | 120.1 GiB (the 129 GB shard set) across both hosts |
| Engram | 105.4 GB IQ4_NL table (+7.6 GB drafter), local SSD-backed lookup, not fully resident RAM |
| Host RAM | 156 GiB observed (125 + 31); approximately 36 GiB remains after non-Engram weights alone |
| GPU memory | 60 GiB nominal; reserve state and scratch before sizing expert caches |
| Storage | 234 GB per host for the complete local set plus operating margin; keep the `../deepseek-v4.1-flash-shared/` relative layout identical on both hosts |
| Initial workload | One request, 4,096-token prompt and 256 generated tokens; configure at least 4,352 total context tokens |

Installed memory is treated as GiB for planning; verify actual usable bytes. The 38 GiB is aggregate headroom, not guaranteed per-host free space. Account separately for pinned buffers, repacking, GPU cache duplicates, context state, and Engram page cache. A full virtual file mapping is not the same as resident memory; measure both RSS and system-wide page-cache use. Configure residency explicitly on both hosts: disable swap or set `vm.swappiness=0`, and `mlock` owned expert weights where the loader supports it. Engram page-cache pressure competes with resident weights for the same RAM, so record the swap and `mlock` policy together with every run's RSS and page-cache figures.

The observed RAM split (125 GiB on A, 31 GiB on B) forces a far more lopsided seed than two-thirds/one-third: start the placement search near 95 GiB of non-Engram weights on A and 24 GiB on B, and treat 24 GiB as B's hard planning ceiling until Step A measures B's actual OS/runtime/Engram-page-cache floor. These are search seeds, not required layer counts. Move the boundary toward A if B needs more headroom, and reject any plan that exceeds a per-host measured budget. GPU-exclusive placement can help but is not assumed.

Keep Engram on a local SSD at every host that performs lookups. Initially allow a complete local checkpoint copy for loader simplicity; later prune unused tensors if supported. Do not read the table over the network during inference. Engram page reads are expected; sustained expert-weight paging is a separate performance failure. SSD type and measured random-read latency are prerequisites to estimating speed.

Use a small supported model only to validate generic transport. Numerical acceptance must also compare this exact IQ2 checkpoint against a trusted single-host offloaded reference, even if that reference is slow. A small unrelated MoE cannot establish DeepSeek architecture correctness.

The objective is usable distributed IQ2 inference with resident non-Engram weights, not proof that single-host execution is impossible. Host A may run the model with GPU placement or disk offloading; measure it as the baseline.

After IQ2 acceptance: test UD-Q2_K_XL for quality, preferably after increasing B to 128 GiB. IQ3 and Q4 are later targets and must not expand the MVP.

## 3. Architecture: move activations, keep weights local

Initial layout:

**Coordinator on A → A's contiguous early layers → B's contiguous later layers → final normalization/head and sampling on B → sampled token ID back to A.**

Each host owns the weights and persistent state for its layers. Within a host, the runtime can split layers across local GPUs and use local RAM for expert weights. Cache misses execute on the local CPU or transfer weights from local RAM to a local GPU, according to the runtime's measured policy.

For tied input/output embeddings, explicitly account for duplication or separate endpoint placement. Large vocabulary heads are not free. Keep logits and sampling on B when possible so a full vocabulary vector does not travel back on every token.

Audit the actual DeepSeek-V4.1 computation graph before selecting the boundary: encoder/decoder dependencies, residual tensors, positional metadata, and Engram token-history inputs must be represented explicitly. A single hidden-state tensor is an illustrative design, not an established contract for this architecture. Each stage performs local Engram lookups for its owned operations, receiving the required token IDs/history through the protocol. Keep KV and any other persistent model state with its owning stage. No Engram table blocks or expert weights should cross the network during steady-state MVP inference.

### Why it can work over 2.5GbE

Illustrative boundary only: a hidden width of 8,192 with two-byte activations produces 16 KiB per token per crossing. At 10 tokens/s, that is about 160 KiB/s plus protocol overhead. The ideal serialization time on a 2.5Gb/s link is about 52 microseconds, but software latency, synchronization, and GPU/host copies add to it.

A 4,096-token prefill at that width produces 64 MiB at one boundary. Ideal transmission time is about 0.215 seconds at 2.5Gb/s and 0.0054 seconds at 100Gb/s, excluding all overhead. Actual models may require additional boundary tensors. Prefill should be chunked with backpressure.

Contrast that with transferring a 32 MiB expert: the ideal time is about 107 ms on 2.5GbE or 2.68 ms on 100GbE. Multiple misses across many layers can destroy decode performance. These are bandwidth illustrations, not predicted model speeds.

### Important performance limit

For one sequential token, latency is approximately the sum of A's execution, boundary transfer/synchronization, B's execution, and token feedback. Stage balancing alone does not halve that sum. For single-stream decode, select the split minimizing total latency subject to memory limits. For multiple independent requests or pipelined prefill, balanced stage service times become more important.

Start with one request and no speculative decoding. Add pipeline concurrency or speculative decoding only after the baseline is correct.

## 4. Testing sequence and purchasing gates

### Step A — establish the machine baseline

Record GPU PCIe generation/width under load, motherboard slot map, CPU affinity, RAM clocks, memory bandwidth, NUMA topology, storage type, free memory, and cooling. Measure host↔GPU copy throughput and local GPU↔GPU transfer behavior rather than assuming peer access works.

Record whether the two hosts connect back-to-back or through a switch, which NIC and driver each side uses, and the configured MTU; evaluate jumbo frames on the dedicated test link, because chunked prefill pays per-packet overhead, and record throughput figures at the configured MTU rather than trusting defaults. Run `iperf3` in both directions at that MTU and benchmark the actual application's framed tensor round trip at 16 KiB, 1 MiB, and 64 MiB. A fast bulk network test does not prove low application latency.

### Step B — single-host inference

Run the exact pinned IQ2 checkpoint on Host A using a confirmed compatible runtime with Engram on local SSD. Allow expert disk offloading for this reference and measure it separately. Compare Strata/ik_llama.cpp only if exact architecture and quantization support is verified. Measure prompt processing separately from generation: begin at 1K and 4K prompt tokens with 256 generated tokens; 16K prompts are a post-MVP stretch test. Set context capacity to prompt plus output, not prompt length alone. Include cold startup, cold Engram cache, and warm repeated runs. Record model revision, runtime commit, build flags, and all placement settings.

Record tokens/s, time to first token, median/p95 inter-token latency, RAM/VRAM peaks, CPU/GPU utilization, disk reads, expert-cache misses where observable, and local transfer bytes. Use the same model, quantization, context, and decoding settings for meaningful comparisons.

### Step C — existing distributed baseline on 2.5GbE

Build llama.cpp with `GGML_RPC=ON` and appropriate local backends, using a pinned commit and that commit's documented executable names/flags. Keep RPC inaccessible outside the private test link.[^4]

Try layer-based placement. Verify actual remote CPU/RAM use, GPU allocation, and tensor residency in logs and process metrics. Check whether the coordinator retains or maps substantial weight copies: this matters when the model exceeds one host's RAM. Capture steady-state network bytes; a layer-split setting is not proof that the implementation sends only one activation message per host boundary.

If this baseline meets the capacity and latency target, stop: maintain configuration and a small launcher instead of building a new runtime.

### Step D — Strata extension only if justified

Proceed if local Strata[^3] clearly performs better on the chosen checkpoint and its source can expose a stable stage boundary without invasive kernel changes. First run two stages on one host; then move stage B to the second host. Require numerical and state equivalence before tuning speed.

### Step E — decide on upgrades

- **RAM:** buy when the measured placement needs it or disk-backed misses prevent acceptable performance.
- **4060 Ti:** buy when extra resident GPU capacity is projected to remove meaningful local expert work/traffic; validate placement experimentally.
- **100GbE:** buy for demonstrated boundary-transfer bottlenecks, large prefill/concurrency needs, or operational model-transfer convenience. If networking accounts for 5% of decode latency, eliminating it entirely can improve speed by only about 5.3%.

A failure of generic RPC at 2.5GbE does not necessarily invalidate a coarse-stage design. Distinguish excess RPC chatter from unavoidable model communication.

## 5. PRD — minimal distributed stage extension

### Product goal

Run DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS across the existing two X399 hosts over 2.5GbE, with non-Engram weights resident across local RAM/VRAM, Engram served from local SSD, and a simple streaming generation API. Deliver measured capacity, correctness, and performance before any RAM, GPU, or NIC purchase. Reuse an existing runtime if it meets these requirements; a custom stage adapter is conditional, not a required deliverable.

This is a proposed extension, not a claim that these APIs already exist in Strata.

### Scope

**MVP:** Linux; Python 3.12; two hosts; NVIDIA GPUs; one pinned model family and quantization; one active request; configurable contiguous layer boundary; local native CPU/GPU kernels; TCP transport; chunked prefill; deterministic greedy decode; metrics; cancellation; bounded memory.

**Excluded:** new quantizers or CUDA kernels, network expert fetching, cross-host tensor parallelism, distributed expert all-to-all, RDMA, live migration, dynamic cluster membership, speculative decoding, multi-tenant scheduling, and transparent failover.

### Required source-audit gate

Before implementation, verify model support, licensing, Python 3.12 dependencies, ability to load only owned tensors, ability to execute a layer interval, ownership of KV/recurrent state, and reuse of local multi-GPU scheduling. Determine whether current shared pointers or shared host allocations prevent isolating stages. If stage isolation requires a broad rewrite, use the working existing-runtime baseline or narrow the model scope instead.

### Functional requirements

1. **Placement manifest:** immutable model fingerprint, tokenizer/config hashes, exact quantization, layer ranges, tensor ownership, GPU assignment, dtype, context limit, and memory budgets. Both hosts reject mismatches before allocation.
2. **Shard loader:** each worker loads only owned tensors. Full checkpoints can be staged locally if storage permits, but runtime RAM must not replicate the entire model on both hosts. No network filesystem in the token path.
3. **Stage interface:** proposed operations `load_stage`, `prefill`, `decode`, `release`, and `health`. Inputs include request ID, token positions, boundary tensors, and explicit architecture-specific state metadata.
4. **Persistent local state:** each stage owns its KV/recurrent state throughout a request. The coordinator stores routing and request bookkeeping, not remote tensor copies.
5. **Transport:** persistent TCP connection; versioned fixed binary header; length-prefixed contiguous payloads; request/sequence IDs; dtype/shape validation; byte limits; deadlines; bounded queues. Avoid pickle and per-layer HTTP calls.
6. **GPU staging:** reusable pinned host buffers where supported. Synchronize producer completion before sending; ensure receive completion before device use. Start with correct synchronous execution, then add overlap only when profiled.
7. **Sampling:** final stage performs normalization, output projection, and sampling, returning token IDs and optional selected-token log probabilities. Debug-only full-logit export is excluded from performance measurements.
8. **Failure behavior:** worker disconnect fails the current request clearly and releases state. No automatic replay of state-mutating decode calls. Cancellation propagates to both workers.
9. **Security:** bind the prototype to isolated/private interfaces with firewall restrictions. Before broader use, add mutual authentication and encrypted transport; never expose an unauthenticated worker to the Internet.
10. **API:** minimal streaming completion endpoint first; add chat-format/OpenAI-compatible request handling after tokenizer and chat-template behavior is validated.
11. **Memory residency policy:** each host runs workers under a documented swap policy (swap disabled or `vm.swappiness=0`) and pins owned expert weights with `mlock` where the loader supports it. Major-fault and swap counters are recorded around every acceptance run; a residency failure is a placement bug to fix, not runtime noise to tolerate.

### Python and Rust boundary

Python should coordinate requests and invoke native stage execution. It must not implement matrix multiplication or quantized expert evaluation in Python, nor expand a large quantized checkpoint into dense PyTorch tensors as an intermediate representation.

Use a small worker process per host initially; let the existing runtime manage its local GPUs. A persistent socket, a compact binary header, and buffer-oriented payloads are sufficient for the POC. Keep any high-level web framework outside the per-layer execution path.

Define the transport and stage interfaces independently of Python object serialization. If profiles later show meaningful Python scheduling or copying overhead, replace the transport/worker supervisor in Rust while preserving the protocol and native kernels. PyO3 or a small C ABI is sufficient for integration. Rewriting CUDA or CPU kernels in Rust is a separate project and not a prerequisite.

### Observability

Per request: prefill/decode timing, boundary bytes, serialization/copy/wait times, per-stage execution, RAM/VRAM peaks, major faults and disk reads, and expert cache/CPU/GPU work if the backend exposes it. Report unavailable metrics explicitly rather than inventing counters.

### Acceptance criteria

- Exact IQ2 checkpoint, tokenizer, and configuration match the pinned manifest on both hosts; no silent substitution of a lower quantization or different release.
- Compare distributed IQ2 outputs against the same checkpoint on a trusted reference runtime using teacher-forced logits on fixed prompts. Establish numeric tolerances from repeatability tests before evaluating the distributed implementation. Greedy agreement is a smoke test, not the sole correctness metric.
- One request completes a 4,096-token prompt plus 256 generated tokens on the existing 128/64 GiB hosts and existing three GPUs over 2.5GbE. Report time to first token and median/p95 inter-token latency independently.
- Non-Engram weights fit within measured per-host resident-memory budgets. No swap or sustained expert-weight disk paging after warmup; major-fault and swap counters recorded under the residency policy (requirement 11) confirm this. Engram SSD reads are explicitly permitted and measured separately, including cold and warm cache behavior.
- Steady-state network captures show bounded activation/token/control traffic, not expert weight or Engram table streaming. Record all additional architecture-required boundary tensors.
- A 30-minute repeated-request run has bounded memory, functional cancellation, and clean cleanup after a deliberately terminated worker; a fresh request succeeds once workers restart.
- Provisional usability target: median decode throughput of at least 3 tokens/s across five 256-token generations following a 4K prompt, with speculation disabled. This is an acceptance target, not a forecast; record measured performance even if the target is missed. Keep all five runs and report variance.
- Run a fixed set of representative coding tasks on IQ2 to check usefulness independently of distribution correctness. Record pass counts and generation budgets; do not infer task quality from KLD alone.
- Separate functional acceptance from performance acceptance. If existing RPC meets both, stop at a launcher/configuration deliverable. If memory residency fails, inspect placement/duplication first; upgrading B to 128 GiB is the first hardware fallback.
- 100GbE is not an MVP dependency. Consider it when measured boundary overhead suggests at least 20% end-to-end improvement, or as a separate post-MVP remote-expert-fetch experiment. For that experiment, measure expert bytes per token, cache hit rate, PCIe/copy costs, and compare against the local-stage baseline. Preserve the 2.5GbE local-weight mode regardless.

### Implementation milestones

1. **Characterize:** hardware, checkpoint fit, local baselines, RPC baseline.
2. **Isolate:** stage interface and same-host two-process correctness.
3. **Distribute:** TCP stages on 2.5GbE, explicit memory accounting, failure handling.
4. **Optimize locally:** layer boundary sweep, expert cache budgets, NUMA/thread affinity, prefill chunk sizes.
5. **Upgrade selectively:** test 128 GB on B, optional 4060 Ti, and 100GbE according to measured bottlenecks.
6. **Rust only if justified:** replace proven overhead while retaining the same conformance tests and protocol.

Do not commit to a development schedule before milestone 1 and the source-audit gate: source isolation and model support are the principal unknowns.

## Sources reviewed

Repository behavior changes; pin commits before testing. Published speeds are not predictions for these hosts.

[^1]: Strata engine reference: https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md
[^2]: Strata local multi-GPU layer splitting: https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md
[^3]: Strata repository/model entry point: https://github.com/Niko1221/Strata
[^4]: llama.cpp RPC documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md
[^5]: ik_llama.cpp expert-cache features: https://github.com/ikawrakow/ik_llama.cpp
[^6]: Unsloth GGUF model card for the pinned checkpoint, per-quant sizing figures (verified live 2026-12-16; UD-IQ2_XXS listed at 300 GB): https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF
