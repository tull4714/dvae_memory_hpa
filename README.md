# MP-DPD+TCN

Digital predistortion (DPD) of wideband power amplifiers (PAs) with a fixed memory polynomial and a small temporal convolutional network (TCN).

This branch contains the training code, the measurement scripts for a real 200-MHz GaN PA, and the simulation studies.

## Method

```
z[n] = MP-DPD(x)[n] + TCN(x)[n]
```

- The memory polynomial (MP) is identified first and then kept fixed.
- The TCN learns only the remaining correction. Its last layer starts at zero, so training starts from the MP-DPD.
- The TCN is causal: 4 layers, kernel size 3, dilations 1, 2, 4, 8 (receptive field of 31 samples).
- In the measurements, every DPD uses the same linear equalizer (65 taps) and amplitude limiter after the model.

## Measured results

GaN PA of T.I.M.E. WebLAB4all (UPC), 1.5 GHz, five 40-MHz OFDM carriers with 16-QAM (about 200 MHz), 983.04 MS/s. The test signal was not used for training.

| DPD | MACs/sample | EVM (%) at 24.8 dBm | ACPR (dB) at 24.8 dBm | EVM (%) at 26.2 dBm | ACPR (dB) at 26.2 dBm |
|---|---:|---:|---:|---:|---:|
| Equalizer only | - | 7.22 | -27.2 | 7.32 | -26.6 |
| MP | 524 | 4.07 | -31.3 | 4.33 | -30.7 |
| GMP | 1,292 | 2.75 | -36.9 | 2.93 | -36.2 |
| GMP-S (`gmpR`) | 1,484 | 2.50 | -37.9 | 2.70 | -37.2 |
| GMP-XL (`gmpX`) | 9,380 | 2.45 | -38.1 | 2.63 | -37.3 |
| MP-DPD+MLP | 3,004 | 1.64 | -38.5 | 1.75 | -37.6 |
| **MP-DPD+TCN** | 3,148 | **1.54** | **-39.4** | **1.61** | **-38.5** |
| MP-DPD+MLP | 9,920 | 1.38 | -40.3 | 1.40 | -39.4 |
| **MP-DPD+TCN** | 9,793 | **1.30** | **-41.3** | **1.31** | **-40.4** |

- Neural networks: mean of 5 training runs at 24.8 dBm and 3 runs at 26.2 dBm.
- MACs include the MP and exclude the common equalizer.
- All results are from one PA and one signal type.

A second session compared the TCN with a deeper MLP (4 hidden layers, 31-sample window) at about 10,000 MACs, with an updated common equalizer (mean of 5 rounds):

| Correction of the MP-DPD | EVM (%) at 24.8 dBm | ACPR (dB) at 24.8 dBm | EVM (%) at 26.2 dBm | ACPR (dB) at 26.2 dBm |
|---|---:|---:|---:|---:|
| MLP, 2 layers, 17 samples | 1.26 | -41.5 | 1.34 | -40.1 |
| MLP, 4 layers, 31 samples | 1.23 | -41.6 | 1.31 | -40.1 |
| **TCN, 4 layers, 31 samples** | **1.16** | **-42.3** | **1.24** | **-41.0** |

## Files

```
MP-DPD+TCN/
├── weblab_pa_model.py         PA modeling: GMP, MLP, and TCN at equal MACs
├── weblab_dpd_train.py        DPD training for the measured PA
├── weblab_dpd_extra_train.py  Training for the extra comparison with a deeper MLP
├── plot_figs.m                Modeling error and output spectrum figures
├── dpd_hard_pa.py             Simulated PAs, first version
├── dpd_hard_pa_lim.py         Simulated PAs with a common amplitude limit
├── dpd_size_sweep.py          TCN and MLP at different sizes
├── dpd_long_memory.py         Simulated trapping PAs with long memory
├── reference_limit.py         Reachable EVM by direct optimization of the PA input
├── plot_pa.py                 AM/AM curves of the simulated PAs
└── TIME Remote User/
    ├── weblab_measure.m       PA measurement without DPD
    └── weblab_dpd.m           Iterative learning control (ILC) and DPD test on the PA
```

## Requirements

- Python 3 with PyTorch, NumPy, SciPy, pandas, and Matplotlib (written for Google Colab with a GPU)
- MATLAB R2021b or later for the measurements
- The `TIME Remote User` package from [T.I.M.E. WebLAB4all](https://csc.upc.edu/en/t-i-m-e-weblab4all/system-and-scoring-details). It belongs to UPC and is not included here. Extract it into `TIME Remote User/`.

The Python scripts use `/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN` by default. To use another folder, set `WEB_DIR` (`weblab_*.py`) or `HARD_DIR` (`dpd_*.py`).

## Measurement workflow

**1. Measure the PA** (MATLAB, in `TIME Remote User/`)

```matlab
weblab_measure('check')      % one test measurement
weblab_measure('tune')       % phase of the two PA inputs
weblab_measure('run')        % main measurements -> weblab_data/
```

**2. Compare PA models** (Colab, after copying `weblab_data/` to the Drive folder)

```python
%run "/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/weblab_pa_model.py"
```

**3. Find the ideal PA input** (MATLAB)

```matlab
weblab_dpd('ilc')            % 24.8 dBm -> weblab_dpd_data/train.mat
weblab_dpd('ilc', 2)         % 26.2 dBm -> weblab_dpd_data2/train.mat
```

**4. Train the DPDs** (Colab, after copying `weblab_dpd_data/` or `weblab_dpd_data2/`; needs `weblab_pa_model.py` in the same folder)

```python
import os
os.environ['DPD_LEVEL'] = '1'            # '2' for 26.2 dBm
os.environ['DPD_SEEDS'] = '1,2,3,4,5'    # '1,2,3' for 26.2 dBm
%run "/content/drive/MyDrive/NonlinearMemory/MP-DPD+TCN/weblab_dpd_train.py"
```

**5. Test the DPDs on the PA** (MATLAB, after copying `waves/` back to the same data folder)

```matlab
weblab_dpd('test')           % 24.8 dBm -> weblab_dpd_data/dpd_results.csv
weblab_dpd('test', 2)        % 26.2 dBm -> weblab_dpd_data2/dpd_results.csv
```

**Optional: compare with a deeper MLP** (4 hidden layers, 31-sample window)

Run `weblab_dpd_extra_train.py` on Colab, extract `extra_waves.zip` into `TIME Remote User/`, and measure all networks in the same rounds:

```matlab
weblab_dpd('extra')          % 24.8 dBm -> weblab_dpd_data/extra/extra_results.csv
weblab_dpd('extra', 2)       % 26.2 dBm -> weblab_dpd_data2/extra/extra_results.csv
```

**6. Plot the figures** (MATLAB, in `MP-DPD+TCN/`, after copying `weblab_model_summary.csv` from step 2 to this folder)

```matlab
plot_figs
```

The measurement and training scripts continue from the last finished step when they are run again.

## Simulations

| Script | Also needs |
|---|---|
| `dpd_hard_pa.py` | - |
| `dpd_hard_pa_lim.py` | - |
| `reference_limit.py` | `dpd_hard_pa_lim.py` |
| `dpd_size_sweep.py` | `dpd_hard_pa_lim.py` |
| `dpd_long_memory.py` | `dpd_hard_pa_lim.py`, `dpd_size_sweep.py` |
| `plot_pa.py` | `dpd_long_memory.py` and the scripts it needs |

The simulated PAs are synthetic models, not measured devices.

## Data

The measured waveforms (`.mat`) are not included because of their size. They can be measured again with the workflow above. Small differences are expected because the response of the remote setup drifts slowly.

## Acknowledgment

The measurements were made with the T.I.M.E. WebLAB4all platform of the Universitat Politècnica de Catalunya (UPC). The PA was provided by J.-B. Urvoy and R. Quaglia (Cardiff University).

## Status

A paper on this method is in preparation. Citation information will be added after publication.
