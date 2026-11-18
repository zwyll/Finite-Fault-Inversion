#!/usr/bin/env python
"""Short end-to-end run of sa_inversion_heatbath_GPU_MPI_v2.main() with tiny annealing settings (GPU path),
to verify loading, station selection, band-pass, FFT precompute, proposals, misfit, checkpoints.
Usage: ~/venvs/ffi/bin/python smoke_test.py [outer=2] [inner=300]"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
sys.path.insert(1, os.environ.get("FFI_ENGINE_DIR") or os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # the engine: next to this script,
# in $FFI_ENGINE_DIR, or at the root of the repository when the script runs in place
import sa_inversion_heatbath_GPU_MPI_v2 as sa
sa.MAX_OUTER = int(sys.argv[1]) if len(sys.argv) > 1 else 2
sa.INNER_PER_TEMP = int(sys.argv[2]) if len(sys.argv) > 2 else 300
sa.WARMUP_MOVES = 200
sa.CHECKPOINT_EVERY_SWEEPS = 1
sa.CHECKPOINT_BASENAME = "smoke_test_model"
sa.RNG_SEED = 1
print(f"smoke test: MAX_OUTER={sa.MAX_OUTER} INNER_PER_TEMP={sa.INNER_PER_TEMP} band {sa.HIGHPASS_CUTOFF_HZ}-{sa.LOWPASS_CUTOFF_HZ} Hz", flush=True)
t0 = time.time()
sa.main()
print(f"smoke test finished in {time.time() - t0:.0f} s", flush=True)
