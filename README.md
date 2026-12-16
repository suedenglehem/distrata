# distrata

Distributed MoE inference POC: DeepSeek-V4.1-Flash-1017 IST-DAS 2.00bpw split across
two hosts over the 10.0.0.0/24 2.5 GbE testnet — tr4 (client: layers 0–29 + head +
sampler) ↔ tr42 (stage server: layers 30–39), per `prd/distributed-moe-recommendation-prd.md`.

- `prd/` — the pinned product requirement doc.
- `notes/` — feasibility audit (`engine-feasibility.md`) and working notes.
- `HANDOFF.md` — live engineering log: shim design, run recipe (port 5201, `env`-pinned
  CUDA devices), firewall/card traps, current debug state, next steps. Keep it current.
- `build-ds4/` — CMake build tree for the patched engine (`strata-dsv41`); the engine
  source lives in `/dd2/speedy/src/dsv41` (patch uncommitted, branch `distrata-stage-shim`).

Run recipe (short form; full details in HANDOFF.md):

```
# tr42 (listens):  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 strata-dsv41 \
#                   --pack … --gpus 0 --layers 30-40 --stage server=5201 --max-context 16384 -v
# tr4  (client):    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_SPLIT=15,15 \
#                   strata-dsv41 --pack … --gpus 0,1 --layers 0-30 \
#                   --stage client=10.0.0.2:5201 --max-context 16384 --ids … --n N -v
```

Card mapping is mandatory: tr4 CUDA ordinals are FASTEST_FIRST (`CUDA_DEVICE_ORDER`
unset) — tr4 device 0 is a 1660Ti (sm_75, dead under CUDA 13). Always launch via
`env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=…` (then entries = nvidia-smi
indices: tr4 3090s = 1,2; tr42 3080Ti = 0).

Status (2026-12-16): **end-to-end works.** Real pair (2×3090 client + 3080Ti server):
prefill 22.90 tok/s (loopback) / 11.05 (real, 16-token), decode 12.81 tok/s (loopback) /
14.33 (real pair) on 16-token prompts. Decode-hang fixed (async mailbox seqs issued only
for local layers — see HANDOFF). ghcr image publish is release-gated: local `strata:src`
(sm_86) validated, not pushed.
