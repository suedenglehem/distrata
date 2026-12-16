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
# tr42 (listens):  env CUDA_VISIBLE_DEVICES=0 strata-dsv41 --pack … --gpus 0 \
#                   --layers 30-40 --stage server=5201 --max-context 32768 -v
# tr4  (client):    env CUDA_VISIBLE_DEVICES=1,2 strata-dsv41 --pack … --gpus 0,1 \
#                   --layers 0-30 --stage client=10.0.0.2:5201 --max-context 32768 --ids … --n N -v
```

Card mapping is mandatory: tr4 CUDA device 0 is a 1660Ti (sm_75, dead under CUDA 13) —
always launch via `env CUDA_VISIBLE_DEVICES=…`; tr42 device 0 is the 3080Ti.
