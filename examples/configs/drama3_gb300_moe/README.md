# Drama 3 block-FP8 experts on NVIDIA GB300

These optional Triton 3.9.0 configurations target a single NVIDIA GB300 (SM103) with the FP8 Fish Audio Drama 3 checkpoint (`E=256, N=512, block_shape=[128, 128]`). Separate up-projection and down-projection tables cover batch sizes 1 through 4096, keeping `BLOCK_SIZE_M=64` and `BLOCK_SIZE_K=128` for bitwise BF16 parity with the installed fallback while enabling Triton TMA (`USE_TMA: true`) on both projections (with non-TMA down projection at `M=1`).

Run from the repository root with `DRAMA3_CHECKPOINT` set to a local checkpoint directory containing `codec.pth`:

```bash
SGLANG_MOE_CONFIG_DIR="$PWD/examples/configs/drama3_gb300_moe" \
  sgl-omni serve --model-path "$DRAMA3_CHECKPOINT" \
  --vocoder.factory.codec_path "$DRAMA3_CHECKPOINT" \
  --tts_engine.engine.moe_runner_backend triton
```

Check the server log for the GB300 configuration filenames and the up/down TMA enable messages. To compare against the installed defaults, restart without `SGLANG_MOE_CONFIG_DIR` while keeping the checkpoint, concurrency, sampling, and CUDA graph settings fixed. Use this override for Drama 3 processes only.
