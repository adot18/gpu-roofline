# MI355X reference run: vultr-1, 2026-12-07

- **Commit:** `66c2e82`
- **Slurm job:** 17884 (8 GPUs, exclusive)
- **Script:** [`../mi355x_probe.sbatch`](../mi355x_probe.sbatch)
- **Stack:** amdgpu 6.14.14, ROCm 7.0.0 (HIP 7.0.51831), kernel 6.8.0-136, SMC fw `0x04560400`
- **Device:** GPU 0 at `0000:75:00.0`, `gfx950:sramecc+:xnack-`, 256 CUs, 288 GiB, 4 MiB L2 + 256 MiB Infinity Cache (L3)

| Metric | Measured | Datasheet | Notes |
|---|---:|---:|---|
| HBM read-only | 6.44 TB/s | 8.0 | 80% |
| HBM copy (R+W) | 4.78 TB/s | | |
| HBM uncoalesced | 0.46 TB/s | | 10.5x waste |
| L2 | 3.26 TB/s | | **Not valid:** an 8 MiB copy takes about as long as one launch (see below) |
| LDS | 61.4 TB/s | | |
| FP32 VALU | 72.6 TFLOP/s | 157 | Not using packed FP32 (`v_pk_fma_f32`) |
| FP32 SFU | 5.8 TOP/s | | |
| BF16 matrix | 2379 TFLOP/s | 2500 | `v_mfma_f32_16x16x32_bf16` |
| FP8 matrix | 4918 TFLOP/s | 5000 | `v_mfma_scale_f32_16x16x128_f8f6f4` |
| FP4 matrix | 8064 TFLOP/s | 10000 | same instruction with `cbsz:4 blgp:4` |
| Eager / Graph launch | 2.61 / 1.60 µs | | |
| PCIe H2D / D2H | 57.1 / 56.6 GB/s | | |
| P2P 1-to-1 / 8-GPU ring | 68.0 / 43.8 GB/s | | One xGMI link per pair |
| Ridge BF16 / FP8 / FP4 | 369 / 764 / 1252 FLOPs/B | | Batch threshold M ≈ 369 / 382 / 313 tokens |

## Timing

- **Full probe:** 1.56 s, of which 0.44 s is setup and 0.79 s is P2P.
- **Whole Slurm job:** 6 s, including all 5 exercises.
- **Partial run** (`--only hbm,launch`): 0.30 s.

## Caveats

1. **The matrix numbers are boost-clock, not sustained.** Each matrix test takes only about 10–25 ms, including the 6-launch "TDP soak". The `rocm-smi` snapshots were taken after the probe had finished and show idle clocks (sclk about 535 MHz). These numbers are therefore close to the datasheet peaks, not the sustained TDP figures in the `mi355x` preset (BF16 1680 / FP8 3400 / FP4 6800).
2. **The L2 test is launch-bound.** 8 MiB of R+W at 3.26 TB/s works out to about 2.6 µs, which is the eager launch floor.
3. **The sweep peaks at 6.85 TB/s at 256 MiB R+W.** That is inside the Infinity Cache, but only about 1.4x the HBM copy plateau of about 4.8 TB/s.
4. **The ILP lesson in exercise 03 doesn't show on MI355X.** One dependent FMA chain gets 71.4 TFLOP/s and eight independent chains get 74.3. With 8 waves per SIMD, the scheduler already hides the latency.
5. **The P2P presets in `engine_roofline.py` (410 / 360 GB/s) are aggregate figures.** The probe measures a single pair of GPUs.

## Files

| File | Contents |
|---|---|
| `hw_mi355x.json` | Feed to `engine_roofline.py --hw` |
| `mi355x.csv`, `sweep.svg` | Transfer-size sweep and its plot |
| `hw_partial.json` | Partial run; skipped metrics are `null` |
| `gpu_roofline*.txt`, `0*_*.txt` | Stdout of the probe and the exercises |
| `env.txt`, `smi_*.txt`, `timing.txt`, `slurm-17884.out` | Environment, `rocm-smi` snapshots, timing log, full Slurm log |
