# Synthetic test case

A complete inversion that runs from the repository alone: no external data, no wave-propagation solver, about 20 MB
of files that a script writes. It is the quickest way to see that an installation works, and it shows every input
file the engine needs.

## What the case is

| | |
|---|---|
| fault | one plane, strike 30°, dip 70°, 6 x 3 patches of 6 km, top edge at 1 km depth |
| data | 12 three-component stations (36 velocity traces of 64 s at 0.1 s) and 16 GNSS sites (48 static offsets), 8 to 58 km from the middle of the fault's top edge |
| waveform kernels | far-field P and S waves of a point shear dislocation in a homogeneous whole space, with a Gaussian pulse of 0.4 s |
| static kernels | rectangular dislocations in a half-space (Okada, 1985; `../Hualien2024/inversion/gnss/okada85.py`) |
| true rupture | two slip patches (peak 2.0 m, Mw 6.75), rake turning from 5° to 35° along strike, rupture velocity 2.4 to 2.8 km/s, rise time tied to slip |
| observations | response of the true rupture, computed with the forward model of the engine, plus noise: 3 % of each station's peak velocity, 2 mm (horizontal) and 5 mm (vertical) on the offsets |
| inversion | 0.05 to 0.25 Hz, zero start, 200 temperature steps of 600 proposals, the options of the reference inversions of the other examples (amplitude term, rupture filter within a patch, smoothing, moment term, joint with the static offsets) |

The kernels stand in for the three-dimensional kernels of the other examples, which are too large for the
repository (4.5 to 7 GB). The same kernels make the data and are used in the inversion, so the test checks the
search of the engine (does it find the rupture it was given), not the quality of the kernels.

## Running it

Requirements as in the root `README.md`: Python 3 with NumPy and SciPy; CuPy and an NVIDIA GPU for the GPU path.
Without CuPy the engine runs the same case on the CPU.

```bash
python make_synthetic_case.py
```

```bash
cd run
```

```bash
python ../../../sa_inversion_heatbath_GPU_MPI_v2.py
```

```bash
python ../check_result.py
```

`make_synthetic_case.py` writes the run directory `run/` (options: `--run-dir`, `--noise`, `--seed`). The engine
prints one line per temperature step and writes `synthetic_model.txt`. `check_result.py` compares that model with
the true rupture, which is stored in columns 7 to 11 of `run/fault_model.txt`, and ends with
`SYNTHETIC TEST: PASS` or `FAIL` (exit status 0 or 1).

Run times on the workstation on which the case was made (one NVIDIA GB10 GPU): engine 13 s on the GPU, 29 s on the
CPU; the other two scripts take about a second each.

## Expected result

`expected_output.txt` is the output of `check_result.py` for the settings as written. Its last part:

```
  measure                                 value   limit   result
  slip correlation                        0.941   >=  0.800  ok
  moment error                             1.7%   <=  10.0%  ok
  peak-slip error                         19.3%   <=  35.0%  ok
  mean-rake error (deg)                     0.1   <=    5.0  ok
  rupture-time error, rms (s)              0.21   <=   0.50  ok
  variance reduction, records             0.965   >=  0.900  ok
  variance reduction, static offsets      0.998   >=  0.980  ok

  md5 of synthetic_model.txt: 0fa456c4659971bce8518ceab0834aba

SYNTHETIC TEST: PASS
```

What the measures say about the method:

- The slip distribution, the moment, the rupture times and the mean rake are recovered. The slip peak comes out
  lower than the truth (1.6 m instead of 2.0 m) because the smoothing term spreads it over the neighbouring patches.
- The rake of a single patch is not recovered: it differs from the truth by 15 to 20° (slip-weighted mean), while
  the mean rake is right to 0.1°. The objective has no smoothing of rake, and neighbouring patches trade off.
  The check therefore tests the mean rake and prints the patch value for information.
- With other random seeds (`RNG_SEED` 2 to 4) the slip correlation was 0.88 to 0.97, the moment error 2.5 to 4.1 %
  and the peak-slip error 5 to 15 %. The limits of the check leave room for this spread.

## The same model on every path

The engine promises the same final model for every way of evaluating the proposals. The case shows it in seconds.
All of the following gave a `synthetic_model.txt` with the md5 printed above (NumPy 2.5.4, SciPy 1.18.1,
CuPy 14.2.0; one machine):

| run | setting changed in `run/run_config.json` | engine time |
|---|---|---|
| GPU, one proposal per kernel launch | none | 13 s |
| GPU, six proposals per kernel launch | `"FAST_GPU_BATCH": 6` | 9 s |
| CPU | `"USE_GPU_FORWARD": false` | 29 s |
| CPU, CuPy not installed | none | 30 s |

With the moves of the timed runs of the paper (`"MOVE_ALL_PARAMS": true, "MOVE_STEP_MODE": "asa"`) the search
takes another path and ends in another model (md5 `0267b8ceb3c1...`, also PASS). That model was again the same
file with one proposal per launch (13 s), with `"FAST_GPU_BATCH": 8` (9 s), and with `"FAST_GPU_BATCH": 6` and
the compiled host path `"FAST_CPU_NATIVE": true` (6 s; needs a C compiler).

A different md5 on another machine is not a failure of the test: other versions of the libraries can change the
last digits, and the search then takes another path to a model of the same quality. `PASS` is the criterion.

## Using the case as a template

`make_synthetic_case.py` writes every file of a run directory in the format the engine reads (see the table in the
root `README.md`): `kernel_manifest.json`, `run_config.json`, `green_functions_matrix_1hz.npy`,
`obs_velocity_raw.txt`, `subfault_distances.txt`, `fault_model.txt`, `mu_area.npy`, `static_gnss_offsets.txt` and
`static_gnss_green_functions.npy`. To set up a case of your own, replace the two kernel functions
(`waveform_kernels`, `static_kernels`) and the observations by your own and keep the rest.
