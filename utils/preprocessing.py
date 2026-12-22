"""Twelve-lead and single-lead ECG signal normalization, filtering, and resampling utilities."""

import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, resample
from scipy.stats import mode

try:
    from biosppy.signals import ecg as bioecg
except ImportError:
    bioecg = None

try:
    import neurokit2 as nk
except ImportError:
    nk = None


def normalize(ecg, sampling_rate=10000):
    return (ecg - ecg.mean()) / (ecg.std() + 1e-6)


def just_mVs(ecg, sampling_rate=10000):
    return ecg / 1000.0


def normalize_v3(ecg, sampling_rate=10000):
    ecg = ecg / 1000.0
    return (ecg - ecg.mean()) / (ecg.std() + 1e-6)


def normalize_v2(ecg, norm_range=(-1, 1), sampling_rate=10000):
    max_voltage = np.max(ecg)
    min_voltage = np.min(ecg)
    a, b = norm_range
    if min_voltage == max_voltage:
        return ecg
    return (b - a) * (ecg - min_voltage) / (max_voltage - min_voltage) + a


def scale(ecg, factor=0.9, sampling_rate=10000):
    return ecg * factor


def zero_mode(ecg, sampling_rate=10000):
    try:
        mode_value, _ = mode(ecg)
        return ecg - mode_value
    except (ValueError, TypeError):
        mode_values, _ = mode(ecg, axis=1, keepdims=False)
        return ecg - mode_values[:, np.newaxis]


def extract_median_beat(ecg, window_size=500, sampling_rate=10000):
    if bioecg is None:
        raise ImportError("biosppy is required for extract_median_beat.")
    leads = 1 if ecg.ndim == 1 else ecg.shape[0]
    median_beats = []
    half_window = window_size // 2
    for lead in range(leads):
        lead_ecg = ecg[lead] if leads > 1 else ecg
        rpeaks, = bioecg.hamilton_segmenter(lead_ecg, sampling_rate=sampling_rate)
        beats = []
        for r_peak in rpeaks:
            start = max(0, r_peak - half_window)
            end = min(len(lead_ecg), r_peak + half_window)
            beat = lead_ecg[start:end]
            if len(beat) == window_size:
                beats.append(beat)
        beats = beats[1:-1]
        if len(beats) < 1:
            raise ValueError("No valid beats found.")
        beats_arr = np.array([b.numpy() if isinstance(b, torch.Tensor) else b for b in beats])
        median_beats.append(np.median(beats_arr, axis=0))
    return median_beats[0] if len(median_beats) == 1 else np.stack(median_beats, axis=0)


def butter_band(ecg, lowcut=0.5, highcut=40, order=4, sampling_rate=10000):
    b, a = butter(order, [lowcut / (sampling_rate / 2), highcut / (sampling_rate / 2)], btype="band")
    return filtfilt(b, a, ecg).copy()


def neurokit_filter(ecg, sampling_rate=300):
    if nk is None:
        raise ImportError("neurokit2 is required for neurokit_filter.")
    if ecg.ndim != 2 or ecg.shape[0] != 12:
        raise ValueError("Expected ECG of shape (12, N)")
    return np.vstack([nk.ecg_clean(lead, sampling_rate=sampling_rate) for lead in ecg])


def butter_highpass(ecg, cutoff=0.5, order=2, sampling_rate=10000):
    b, a = butter(order, cutoff / (0.5 * sampling_rate), btype="high", analog=False)
    return filtfilt(b, a, ecg)


def butter_lowpass(ecg, cutoff=40, order=2, sampling_rate=10000):
    b, a = butter(order, cutoff / (0.5 * sampling_rate), btype="low", analog=False)
    return filtfilt(b, a, ecg)


def notch(ecg, freq=50, quality_factor=30, sampling_rate=10000):
    b, a = iirnotch(freq / (0.5 * sampling_rate), quality_factor)
    return filtfilt(b, a, ecg)


def upsample_ecg(ecg_signal, sampling_rate=300, new_rate=500):
    num_samples = int(len(ecg_signal) * new_rate / sampling_rate)
    return resample(ecg_signal, num_samples)


def ecg_fm_reorder_leads(ecg, current_order=None, sampling_rate=250):
    target_order = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    if current_order is None:
        current_order = target_order
    if len(current_order) != 12 or ecg.shape[0] != 12:
        raise ValueError("ECG must have 12 leads for ECG-FM preprocessing")
    reorder_indices = [current_order.index(lead) for lead in target_order]
    return ecg[reorder_indices, :]


def ecg_fm_resample(ecg, current_rate=250, target_rate=500, sampling_rate=250):
    if current_rate == target_rate:
        return ecg
    if ecg.ndim == 1:
        return upsample_ecg(ecg, sampling_rate=current_rate, new_rate=target_rate)
    return np.array([upsample_ecg(lead, sampling_rate=current_rate, new_rate=target_rate) for lead in ecg])


def ecg_fm_standardize(ecg, sampling_rate=250):
    if ecg.ndim == 1:
        return normalize(ecg, sampling_rate=sampling_rate)
    return np.array([normalize(lead, sampling_rate=sampling_rate) for lead in ecg])


def ecg_fm_handle_constant_leads(ecg, strategy="zero", sampling_rate=250):
    def _fix(lead):
        if np.std(lead) < 1e-6:
            return np.zeros_like(lead) if strategy == "zero" else np.full_like(lead, np.mean(lead))
        return lead
    if ecg.ndim == 1:
        return _fix(ecg)
    return np.array([_fix(lead) for lead in ecg])


def ecg_fm_segment_nonoverlapping(ecg, segment_length=2500, sampling_rate=500):
    if ecg.ndim == 1:
        ecg = ecg.reshape(1, -1)
    n_leads, n_samples = ecg.shape
    num_segments = n_samples // segment_length
    if num_segments == 0:
        return np.empty((0, n_leads, segment_length))
    return np.array([ecg[:, i * segment_length : (i + 1) * segment_length] for i in range(num_segments)])


def ecg_fm_full_preprocessing(ecg, current_rate=250, current_order=None, sampling_rate=250, return_all_segments=True):
    ecg = ecg_fm_reorder_leads(ecg, current_order, sampling_rate)
    ecg = ecg_fm_resample(ecg, current_rate, target_rate=500, sampling_rate=sampling_rate)
    ecg = ecg_fm_handle_constant_leads(ecg, strategy="zero", sampling_rate=sampling_rate)
    ecg = ecg_fm_standardize(ecg, sampling_rate)
    segments = ecg_fm_segment_nonoverlapping(ecg, segment_length=2500, sampling_rate=500)
    if len(segments) == 0:
        raise ValueError("Input ECG is too short to form any complete 5-second segments at 500Hz")
    return segments if return_all_segments else segments[0]


def ecg_fm_second_segment_preprocessing(ecg, sampling_rate=250):
    if ecg.ndim != 2 or ecg.shape[0] != 12:
        raise ValueError("Expected ECG of shape (12, N)")
    if sampling_rate != 250:
        raise ValueError("Expected input sampling rate of 250Hz")
    second_segment = ecg[:, int(5 * sampling_rate) : int(10 * sampling_rate)]
    return ecg_fm_full_preprocessing(
        second_segment, current_rate=sampling_rate, sampling_rate=sampling_rate, return_all_segments=False
    )


def ecg_fm_simpler(ecg, sampling_rate=250):
    s0, s1 = int(5 * sampling_rate), int(10 * sampling_rate)
    if ecg.ndim == 1:
        return upsample_ecg(ecg[s0:s1], sampling_rate=sampling_rate, new_rate=500)
    return np.array([upsample_ecg(lead, sampling_rate=sampling_rate, new_rate=500) for lead in ecg[:, s0:s1]])
