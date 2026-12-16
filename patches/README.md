# Stage shim patches (the two-host code)

These three `git am`-able patches are the engine-side code that runs one
DeepSeek-V4.1-Flash model across two machines (tr4 client: layers 0–29 + head on
2×3090; tr42 server: layers 30–39 on a 3080 Ti, TCP :5201, wire magic "DST4").

| Patch | Contents |
|---|---|
| 0001 | The stage shim: `--layers a-b` + `--stage client=HOST:PORT\|server=PORT`, phantom remote device, per-token hop protocol, decode-hang fix (mailbox seqs only for non-remote layers) |
| 0002 | Launch-check sticky probe (`DS4_LAUNCH_CHECK`) + sticky clear at `forward_serial` entry |
| 0003 | Sticky clear before sampler launches — makes `--serve` mode survive the load-sticky CUDA error |

Apply onto a speedy checkout (the `distrata-stage-shim` branch = upstream + these
patches; the branch is also pushed to `github.com/suedenglehem/Speedy`):

    cd /dd2/speedy
    git am patches/0001-*.patch patches/0002-*.patch patches/0003-*.patch

Build: `cmake --build build-ds4 -j 32` (see README.md for the run recipe).
Cards MUST be pinned: `CUDA_DEVICE_ORDER=PCI_BUS_ID` (tr4 ordinals are FASTEST_FIRST).
