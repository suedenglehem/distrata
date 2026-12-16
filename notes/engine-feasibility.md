# strata-dsv41 multi-host feasibility audit (2026-12-16)

Source: `/dd2/speedy/src/dsv41/` (ds4_model.cu 10.5k lines, ds4_main.cpp server, ds4_kernels.*).
Question: can the engine (1) load only owned tensors, (2) execute a layer interval, (3) keep per-stage state at a boundary?

**Verdict: YES — the engine already contains a generic multi-lane pipeline; extending it to a second host is a thin network shim, not a rewrite.**

## The seam (already in the code)
- **Per-layer ownership**: `Layer{ int dev; int grp; ...}` (ds4_model.cu:646,683). Placement assigns *contiguous layer ranges* per group, proportional to free memory (:2395-2413); `l.dev = groups[l.grp].mem[0]` (:2475).
- **`DS4_SPLIT=a,b,..` env** (:2462): force layer counts per group — existing knob for choosing the cut point (e.g. `--tp 2` + `DS4_SPLIT=30,10`).
- **Decode loop = stage loop**: `run_dev(di,...)` (:9596) iterates *all* layers, `continue`s layers not on `di`, on first owned layer does `xfer_get(hand_xfer(...))` (wait prev group's hand-off), then per layer pulls any *remote* source-KV rows via `xfer_get`, runs `layer()`, and on the last owned layer `xfer_put(hand_xfer(...))` to the next group. This is exactly a distributed stage loop.
- **Boundary protocol** = `Xfer` (ds4_kernels.cuh:286): ≤4 (src,dst,bytes) segments; `xfer_put` = D2H copies + system-fenced seq flag (:2598); `xfer_get` = device spin on flag + H2D (:2621). Hand-off payload `hand_xfer` (:9580): `[h | pre | topk | cand]`, sizes `T·hc·D·4 | T·32 | T·512·4 | T·cand_stride·4` → **≈86 KiB/token** (hc_mult=4 → h is 4×5120 fp32 = 80 KiB; boundary is NOT one tensor but is fully enumerated). 2-slot pipelining on the chunk path.
- **Cross-group KV already handled**: `Src{ ckv[devs], ik[devs], remote, x_stage, x_flag }` — when a KV source layer lives in another group, its writer pushes new rows (host-mapped, slot `win%2`) and readers `xfer_get` them into their local ckv (:7999, :8563/:8583 prefill, :9627-9648 decode). KV sources: `kv_source_layer_ids 2,8,14,20`, `index_source_layer_ids 2,8,14,20,24,28,32,36` (ds4.txt) → for a cut at layer 30, stage B needs the 4 ckv + 6 more ik streams from A: ~O(1 KiB/token) — negligible; ckv rows are FP4-compressed (`ckv_rb()`).
- **Load gating**: `load_dense(di)` skips every layer with `l.dev != di` (:4109) — per-device tensor loading is already ownership-driven. Engram: `engram.wkv/wkv/gate` load only inside owned eg-layers (:4155+); stage A owns eg_layers [1,14] → B touches the Engram file not at all. Expert blob planning (`ffn.experts.`, :1859/:2001) runs per Layer — *verify during impl* it's equally dev-gated (likely yes, it's the VRAM placement path).

## What the extension touches (proposed `--layers a-b`, `--stage peer:port`)
1. `Options` + 2 fields; env parse in ds4_main.cpp.
2. New `ds4_net.{hpp,cpp}` (~150 lines): blocking framed TCP send/recv of `Xfer` + seq acks; TCP_NODELAY; connection initiated **from tr4** (tr4 INPUT firewall drops tr42-initiated — measured).
3. `Impl::load`: phantom `Dev` for the remote stage (no `cudaSetDevice` — guard the ~5 call sites that touch a dev blindly: 935/1417/2114/2620/9598); skip hmap/alloc for it; add `--layers` gate to ownership assignment so coord loads [0,a), worker loads [a,N)+head+norms.
4. `run_dev` remote branch: replace the final `xfer_put(hand...)` + ckv `xfer_get` with socket send/recv; worker side = same function, entry = socket recv, exit = send logits (or final `hand` then head).
5. Sampler: head lives with the last stage → stage B returns logits rows (~0.4–0.5 MB fp32/token ≈ 1.5–2 ms @2.47Gb/s) — acceptable at decode latencies; alternative (send 20 KiB hidden, head on A) is a later optimization.
6. Off switches for MVP: `--dspark off` (drafter's taps/mtp would cross the wire), `--vision off`, slots/checkpoint off (single conversation).

## Non-blockers / accepted risks
- No socket code exists anywhere in the engine (grep: zero) → net module is new but tiny.
- Prefill across the boundary: chunk-path hand-off 8192-token chunks ≈ 671 MB hop → 2.2 s at line rate; pipelined (2 slots) and overlappable; decode is the POC target, chunk-path TCP branch is phase 2.
- `slot_save/restore/checkpoint` would need two-phase coordination — out of scope for the POC.
- Numerics: both sides run the *same* kernels — parity test = single-host full model vs split, greedy token compare.

## Capacity math check (matches PRD seed)
Experts = 384×7.39 MiB ≈ 2.76 GiB/layer → tr42 RAM budget ~24 GiB ⇒ **cut at layer 30/40** (B: 10 layers, 27.6 GiB — trim to 8–9 after KV-ring accounting; A keeps 30–32 ≈ 88 GiB < 125 GiB ✓).
Boundary traffic decode: 86 KiB/token ≈ 0.28 ms — ~100× smaller than per-stage compute. Network is not the constraint; RAM is.
