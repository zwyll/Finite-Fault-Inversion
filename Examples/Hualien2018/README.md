# Hualien 2018: inputs of the first test case

The two data files that came with the first upload of the engine, and the settings that used to be its defaults:

| file | what it is |
|---|---|
| `Velocity_Record_Hualien2018_GF_90sec_inverse.txt` | observed velocity, 6 stations x 3 components x 7,500 samples at 0.012 s |
| `subfault_distances.txt` | hypocentral distance of the 190 patches (19 x 10) |
| `run_config.json` | data layout, file name, bounds and moment target of this case |

The kernel matrix of this case (`green_functions_matrix_1hz.npy`) is not in the repository, so the case cannot be run
from here. It is kept to document the input formats and the former defaults.
