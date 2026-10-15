"""Explicit CPU/GPU Meyer–Yamada objective for reciprocal-kernel inversion.

Uses the legacy Fortran-style coefficient construction, with frequency supports
derived from its FFT bins, rather than a DWT level-label approximation. This
module is opt-in; it does not change the standalone legacy script's defaults.
"""
import math
import numpy as np


class MeyerYamadaObjective:
    def __init__(self, module, config):
        self.module = module
        self.npoints = module.N_POINTS_USED
        self.nfft = 1 << (self.npoints - 1).bit_length()
        settings = config.get('wavelet', {})
        allowed = {'level', 'frequency_min_hz', 'frequency_max_hz', 'correlation_start_hz'}
        if not isinstance(settings, dict) or set(settings) - allowed:
            raise ValueError('Unknown wavelet setting; expected ' + ', '.join(sorted(allowed)))
        self.level = settings.get('level', 9)
        maximum = int(math.log2(self.nfft)) - 2
        if type(self.level) is not int or not 1 <= self.level <= maximum:
            raise ValueError(f'wavelet.level must be an integer in [1, {maximum}] for this fitting window')
        fmin = float(settings.get('frequency_min_hz', config.get('synthetic_highpass_hz') or 0.1))
        fmax = float(settings.get('frequency_max_hz', config['lowpass_hz']))
        if not 0 < fmin < fmax <= module.NYQUIST:
            raise ValueError('Wavelet frequency limits must satisfy 0 < min < max <= Nyquist')
        split = settings.get('correlation_start_hz')
        if split is not None:
            split = float(split)
            if not math.isfinite(split) or not fmin < split < fmax:
                raise ValueError('correlation_start_hz must lie strictly inside the frequency limits, or be null')
        self.bands = []
        bin_hz = module.FS / self.nfft
        for index in range(self.level + 1):
            # B0 contains only FFT bins 1 and 2; it is not a DC approximation.
            k = 2 ** (index + 1)
            lo, hi = (bin_hz, 2 * bin_hz) if index == 0 else (k * bin_hz / 3, 4 * k * bin_hz / 3)
            if hi > fmin and lo < fmax:
                center = math.sqrt(lo * hi)
                group = 'correlation' if split is not None and center >= split else 'amplitude'
                self.bands.append(dict(index=index, support_hz=[lo, hi], center_hz=center, group=group))
        if not self.bands or not any(b['group'] == 'amplitude' for b in self.bands):
            raise ValueError('Wavelet selection must include at least one amplitude band')
        if split is not None and not any(b['group'] == 'correlation' for b in self.bands):
            raise ValueError('The requested wavelet split selects no correlation bands')
        self.tables = {}
        with np.errstate(divide='ignore', invalid='ignore'):
            self.c1 = module._myw_response(np.asarray(2 * np.pi)).item()
            self.c2 = module._myw_response(np.asarray(np.pi)).item()
            for b in self.bands:
                if b['index'] == 0:
                    continue
                k = 2 ** (b['index'] + 1)
                omega = 2 * np.pi * np.arange(k) / k
                self.tables[b['index']] = (module._myw_response(omega), module._myw_response(omega + 2 * np.pi))
        self.gpu_tables = {}
        self.metadata = dict(type='meyer_yamada', implementation='fortran_fft_coefficients',
            nfft=self.nfft, level=self.level, frequency_limits_hz=[fmin, fmax],
            correlation_start_hz=split, bands=self.bands, band_normalization=False,
            reduction='mean over coefficients, sum over traces, mean over bands within each group',
            boundary='zero pad fitting window to next power of two; periodic FFT extension',
            selection='include bands whose supports overlap the frequency interval; not a brick-wall filter')

    def coefficients(self, values, xp=np):
        values = values.reshape(-1, self.npoints)
        spectrum = xp.fft.fft(values, n=self.nfft, axis=-1) / self.nfft
        tables = self.tables
        if xp is not np:
            device = xp.cuda.runtime.getDevice()
            if device not in self.gpu_tables:
                self.gpu_tables[device] = {b: tuple(xp.asarray(v) for v in pair) for b, pair in self.tables.items()}
            tables = self.gpu_tables[device]
        output = []
        for band in self.bands:
            index = band['index']
            if index == 0:
                output.append(xp.stack([
                    2 * (spectrum[:, 1] * self.c1).real,
                    2 * (spectrum[:, 1] * self.c2 + spectrum[:, 2] * self.c1).real,
                    2 * (-spectrum[:, 1] * self.c2 + spectrum[:, 2] * self.c1).real], axis=1))
            else:
                k = 2 ** (index + 1)
                r1, r2 = tables[index]
                output.append(xp.fft.ifft(spectrum[:, :k] * r1 + spectrum[:, k:2*k] * r2, axis=1).real * (2*k))
        return output

    def evaluate(self, observed, synthetic, l1_weight, l2_weight, xp=np):
        low = xp.float64(0)
        high = xp.float64(0)
        counts = {'amplitude': 0, 'correlation': 0}
        for band, o, s in zip(self.bands, self.coefficients(observed, xp), self.coefficients(synthetic, xp)):
            counts[band['group']] += 1
            if band['group'] == 'amplitude':
                delta = s - o
                low += (l1_weight * xp.mean(xp.abs(delta), axis=1) + l2_weight * xp.mean(delta*delta, axis=1)).sum()
            else:
                oc = o - o.mean(axis=1, keepdims=True)
                sc = s - s.mean(axis=1, keepdims=True)
                ov = xp.mean(oc*oc, axis=1)
                sv = xp.mean(sc*sc, axis=1)
                valid = (ov > 1e-16) & (sv > 1e-16)
                corr = xp.mean(oc*sc, axis=1) / xp.sqrt(xp.maximum(ov*sv, 1e-300))
                # One penalty per invalid trace, matching the CPU definition.
                high += xp.where(valid, 1 - xp.clip(corr, -1, 1), 1.).sum()
        low /= counts['amplitude']
        high /= max(counts['correlation'], 1)
        total = self.module.WAVELET_LOW_GROUP_WEIGHT * low + self.module.WAVELET_HIGH_GROUP_WEIGHT * high
        return total, low, high

    def cpu(self, obs, syn, n_traces, n_points, wavelet='myw', level=9,
            l1_weight=.5, l2_weight=.5, highfreq_start=2, return_details=False):
        if n_points != self.npoints or len(obs) != n_traces*n_points:
            raise ValueError('Wavelet fitting-window dimensions changed')
        total, low, high = self.evaluate(obs, syn, l1_weight, l2_weight)
        details = dict(low_sum=float(low), high_sum=float(high), l1l2_sum=float(low), corr_sum=float(high),
            W_low=self.module.WAVELET_LOW_GROUP_WEIGHT, W_high=self.module.WAVELET_HIGH_GROUP_WEIGHT)
        return (float(total), details) if return_details else float(total)

    def gpu(self, obs, syn, n_traces, n_points, level, l1_weight, l2_weight,
            highfreq_start, return_breakdown=False):
        import cupy as cp
        if n_points != self.npoints or obs.size != n_traces*n_points:
            raise ValueError('Wavelet fitting-window dimensions changed')
        total, low, high = self.evaluate(obs, syn, l1_weight, l2_weight, cp)
        return (total, float(low), float(high)) if return_breakdown else total

    def print_summary(self, fs_hz, level):
        print('MYW bands (actual FFT supports): ' + ', '.join(
            f"B{b['index']} {b['support_hz'][0]:.5f}–{b['support_hz'][1]:.5f} Hz: {b['group']}" for b in self.bands), flush=True)


def configure_wavelet(module, config):
    """Install only for the explicit adapter mode; restore defaults on reuse."""
    hooks = ('compute_wavelet_misfit', 'compute_myw_wavelet_misfit_gpu', '_print_wavelet_group_summary')
    if not hasattr(module, '_reciprocal_original_wavelet_hooks'):
        module._reciprocal_original_wavelet_hooks = {name: getattr(module, name) for name in hooks}
    for name, value in module._reciprocal_original_wavelet_hooks.items():
        setattr(module, name, value)
    module._reciprocal_wavelet = None
    mode = config.get('misfit', 'time')
    if mode not in ('time', 'wavelet'):
        raise ValueError('misfit must be time or wavelet')
    if mode == 'time':
        if 'wavelet' in config:
            raise ValueError('wavelet settings require misfit=wavelet')
        return
    objective = MeyerYamadaObjective(module, config)
    module.USE_WAVELET_MISFIT = True
    module.USE_L1L2_CORR_TIME_MISFIT = False
    module.USE_GPU_MYW_ACCEL = True
    module.WAVELET_TYPE = 'myw'
    module.MYW_IMPLEMENTATION_MODE = 'fortran'
    module.WAVELET_LEVEL = objective.level
    module.WAVELET_BAND_NORMALIZE_LOW = False
    module.compute_wavelet_misfit = objective.cpu
    module.compute_myw_wavelet_misfit_gpu = objective.gpu
    module._print_wavelet_group_summary = objective.print_summary
    module._reciprocal_wavelet = objective
