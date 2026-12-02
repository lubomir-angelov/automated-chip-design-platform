---
name: device-characterization
description: Use for photonic device measurements, instrument drivers and sweeps, calibration and de-embedding, spectral fitting and parameter extraction, wafer/die traceability, and ML models trained on measurement data.
---

1. Trace acquisition, raw storage, calibration, parameter extraction, and reporting as distinct stages. Keep raw measurements immutable and label calibrated or derived values explicitly. Keep instrument control separate from analysis so analysis runs on stored data.
2. Link every measurement to its wafer, die, device or cell name, layout and PDK version, instrument, settings, and timestamp. Store units with values, e.g. `wavelength_nm`, `power_dbm`, `loss_db_per_cm`. Distinguish dB from dBm and linear from logarithmic quantities.
3. Record the calibration reference, method, and date for each calibrated result, such as grating-coupler or fiber-to-fiber de-embedding and cut-back loss. Fail clearly when a required calibration is missing or stale instead of using raw values silently.
4. For fitted parameters such as resonance wavelength, Q factor, extinction ratio, or propagation loss, record the model, initial guess, bounds, and fit quality. Return uncertainty where the method provides it. Flag fits that did not converge or that hit a bound.
5. For ML on measurement data, assign devices to train and evaluation splits by wafer or die before sampling, so no group crosses splits for the claimed evaluation unit. Record the dataset version, model checkpoint, and seed.
6. Verify with a small recorded or synthetic sweep. Do not drive real instruments or lasers unless the user authorizes it. Treat unpublished measurement data as sensitive.
