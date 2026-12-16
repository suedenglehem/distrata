# distrata

Distributed MoE inference POC: DeepSeek-V4.1-Flash-1017 IST-DAS 2.00bpw split across
two hosts over the 10.0.0.0/24 2.5 GbE testnet — tr4 (client: layers 0–29 + head +
sampler, 2×RTX 3090) ↔ tr42 (stage server: layers 30–39, RTX 3080 Ti), per
`prd/distributed-moe-recommendation-prd.md`. **Served today as an OpenAI/Anthropic
API on `http://10.0.0.1:8080/v1`** — decode 18–20 tok/s over the wire.

- `stage.sh` — the runner: `start [ids] [n]` (benchmark windows), `serve` (HTTP
  front-end on :8080), `stop`, `status`, `stats`. It fires everything on both hosts.
- `patches/` — the engine-side two-host code as three `git am` patches + README:
  the stage shim (`--layers a-b` + `--stage client/server`, TCP :5201 wire, decode-hang
  fix), the launch sticky probe, the sampler sticky fix (serve mode).
- `serve-split.json` — serve-mode engine config (git-excluded, chmod 600: holds the
  API key). Shape documented in HANDOFF.md.
- `prd/` — the pinned product requirement doc.
- `notes/` — feasibility audit (`engine-feasibility.md`) and working notes.
- `HANDOFF.md` — live engineering log: traps, measurements, next steps. Keep it current.
- `build-ds4/` — CMake build tree for the patched engine (`strata-dsv41`).

The two-host code: it compiles inside the speedy engine tree
(`/dd2/speedy/src/dsv41`), is committed on branch `distrata-stage-shim`
(pushed to `github.com/suedenglehem/Speedy`, head 95a4c30), and is exported into
this repo as `patches/` — so the full story is reproducible from this repo alone:

```
# 1. engine: apply the patches onto a speedy checkout (full clone, NOT shallow —
#    shallow clones cannot push; `git fetch --unshallow` fixes them)
cd /dd2/speedy
git am <this-repo>/patches/0001-*.patch patches/0002-*.patch patches/0003-*.patch
cmake -S . -B build-ds4 -DSPEEDY_TARGET=dsv41 … ; cmake --build build-ds4 -j 32
# 2. tr42: copy the binary (e.g. scp to /dd2/andrei/distrata/bin/strata-dsv41) and
#    the pack dir; GGUFs live in tr42's models dir. No sudo needed on tr42.
# 3. run: from tr4, ./stage.sh serve  (tr42 SSH must be reachable)
#    chat: POST http://10.0.0.1:8080/v1/chat/completions (key in serve-split.json;
#    streaming works; Anthropic-compatible /v1/messages). ./stage.sh stop to end.
```

Card mapping is mandatory: tr4 CUDA ordinals are FASTEST_FIRST (`CUDA_DEVICE_ORDER`
unset) — tr4 device 0 is a 1660Ti (sm_75, dead under CUDA 13). Always launch via
`env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=…` (then entries = nvidia-smi
indices: tr4 3090s = 1,2; tr42 3080Ti = 0). `stage.sh` and the serve front-end do
this themselves; manual runs must not skip it.

Run recipe (short form; full details in HANDOFF.md):

```
# tr42 (listens):  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 strata-dsv41 \
#                   --pack … --gpus 0 --layers 30-40 --stage server=5201 --max-context 16384 -v
# tr4  (client):    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_SPLIT=15,15 \
#                   strata-dsv41 --pack … --gpus 0,1 --layers 0-30 \
#                   --stage client=10.0.0.2:5201 --max-context 16384 --ids … --n N -v
```

The tr42 server accepts exactly ONE client connection per start — `stage.sh start`
and `stage.sh serve` restart it on every invocation.

Status (2026-12-16): **end-to-end works, served.** Benchmark (`stage.sh start`):
prefill 10.84 / decode 14.36 tok/s real pair (22.90/12.81 loopback). Served
(`stage.sh serve`): decode 18–20 tok/s, prefill 18–30 tok/s, chat + streaming +
`/health` verified end-to-end (sample_tokens sticky fix, patch 0003). Decode-hang
fixed (async mailbox seqs issued only for local layers — see HANDOFF). ghcr image
publish is release-gated: local `strata:src` (sm_86) validated, not pushed.
