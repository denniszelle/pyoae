"""Module with noise-estimation functions."""

from typing import TypedDict

import numpy as np
import numpy.typing as npt

from pyoae import generator
from pyoae.dsp import math
from pyoae.dsp import spectral


NUM_NOISE_BINS_PER_SIDE = 5
"""Number of noise bins close to DPOAE frequency."""

MIN_SNR = 10
"""Minimum signal-to-noise ratio in dB to accept a DPOAE."""

MAINS_FREQ = 50.0
"""Mains frequency in Hz. Its multiples are excluded from noise bins."""

MAINS_EXCLUSION_MAX_FREQ = 2000.0
"""Multiples of the mains frequency are excluded up to this frequency in Hz."""


class PulseDpoaeNoiseOptions(TypedDict):
    """Typed dictionary with parameters for pDPOAE noise estimation."""

    f_signal: float
    """Center frequency of broad-band signal in Hz."""

    signal_bw: float
    """Signal bandwidth in Hz."""

    num_noise_bins: int
    """Number of noise bins per side used for noise estimation."""

    ramp_size: int
    """Size of cosine-shaped rising and falling edges for windowing.

    If ramp size is 0, no windowing before filtering will be applied.
    """


def default_pdpoae_noise_options(
    samplerate: float,
    fdp: float,
    f2: float,
    ramp_duration: float = 2.0
) -> PulseDpoaeNoiseOptions:
    """Returns default options for pDPOAE spectral noise estimation."""
    t_hw_sp = generator.short_pulse_half_width(f2) * 1E-3
    bw = round(1 / t_hw_sp)
    ramp_size = int(ramp_duration * 1E-3 * samplerate)

    return {
        'f_signal': fdp,
        'signal_bw': bw,
        'num_noise_bins': NUM_NOISE_BINS_PER_SIDE,
        'ramp_size': ramp_size
    }


def is_mains_bin(idx: int, df: float) -> bool:
    """Return True if bin `idx` is the bin closest to a mains multiple.

    Only multiples up to MAINS_EXCLUSION_MAX_FREQ are considered.
    """
    f = idx * df
    if f > MAINS_EXCLUSION_MAX_FREQ:
        return False
    return abs(f - MAINS_FREQ * round(f / MAINS_FREQ)) < 0.5 * df


def cdpoae_noise_bins(
    idx_signal: int,
    num_max_bins: int,
    num_noise_bins: int = NUM_NOISE_BINS_PER_SIDE,
    df: float | None = None,
) -> npt.NDArray[np.int_]:
    """Calculates the indices of noise bins for continuous signals.

    Takes `num_noise_bins` bins on each side of the signal bin. If the
    frequency resolution `df` (Hz) is given, bins at multiples of the mains
    frequency up to MAINS_EXCLUSION_MAX_FREQ are skipped and replaced by the
    next bin further out.
    """
    if idx_signal < 0:
        err = f'Signal index {idx_signal} must be positive.'
        raise ValueError(err)

    if idx_signal > num_max_bins:
        err = f'Signal index {idx_signal} out of bounds ({num_max_bins}).'
        raise ValueError(err)

    def side_bins(step: int) -> list[int]:
        bins = []
        idx = idx_signal + step
        while len(bins) < num_noise_bins and 0 <= idx < num_max_bins:
            if df is None or not is_mains_bin(idx, df):
                bins.append(idx)
            idx += step
        return bins

    left_bin_idx = side_bins(-1)[::-1]
    right_bin_idx = side_bins(1)
    noise_bins = np.array(left_bin_idx + right_bin_idx, dtype=np.int_)
    if noise_bins.size == 0:
        raise ValueError("No valid noise bins (signal too close to edges).")
    return noise_bins


def pdpoae_noise_bins(
    idx_signal: int,
    df: float,
    signal_bw: float,
    num_max_bins: int,
    num_noise_bins: int = NUM_NOISE_BINS_PER_SIDE
) -> npt.NDArray[np.int_]:
    """Calculates the indices of noise bins for pulsed signals."""
    if idx_signal < 0:
        raise ValueError('Signal index must be positive.')

    if idx_signal > num_max_bins:
        raise ValueError('Signal index out of bounds.')

    num_signal_bins = int(np.ceil(signal_bw / df))

    if num_signal_bins % 2 == 0:
        # ensure odd number of bins centered around idx_signal
        num_signal_bins += 1

    num_signal_side_bins = int(0.5 * (num_signal_bins - 1))
    signal_left_bnd = idx_signal - num_signal_side_bins
    signal_right_bnd = idx_signal + num_signal_side_bins + 1

    idx_left_start = signal_left_bnd - num_noise_bins
    idx_right_start = signal_right_bnd + 1
    idx_right_end = idx_right_start + num_noise_bins


    left_bin_idx = np.arange(
        max(0, idx_left_start),
        max(0, signal_left_bnd)
    )
    right_bin_idx = np.arange(
        min(num_max_bins, idx_right_start),
        min(num_max_bins, idx_right_end)
    )

    return np.concatenate([left_bin_idx, right_bin_idx])


def estimate_cdpoae_spectral_noise(
    y: npt.NDArray[np.float64],
    num_samples: int,
    f_signal: float,
    samplerate: float
) -> float:
    """Estimate narrow-band noise around a harmonic's bin as RMS amplitude.

    Returns:
        Noise RMS (same units as y's amplitude; per-bin, not per Hz).
    """
    # Detrend (remove DC) to reduce leakage into neighbors
    y = np.asarray(y, dtype=np.float64)
    y = y - y.mean()

    # TODO: add ramp?
    mag = np.abs(spectral.cplx_spectrum(y))

    # Convert to **RMS** per bin (sine RMS = peak / sqrt(2))
    mag_rms = mag / np.sqrt(2.0)

    # Locate signal bin (coherent sampling assumed)
    # Since we're ensuring that continuous primary tones
    # exhibit an integer number of periods within an
    # acquisition block, we're save to use the following
    # formula.
    idx_signal = int(round(f_signal * num_samples / samplerate))
    # Alternatively search for the closest bin using the fft
    # frequencies:
    # frequencies = np.fft.rfftfreq(num_samples, d=1/samplerate)
    # idx_signal = np.argmin(np.abs(frequencies - f_signal))

    noise_bins = cdpoae_noise_bins(
        idx_signal, mag_rms.shape[0], df=samplerate / num_samples
    )
    return math.rms(mag_rms[noise_bins])


def batch_pdpoae_spectral_noise(
    y: npt.NDArray[np.float64],
    num_samples: int,
    f_signal: float,
    signal_bw: float,
    samplerate: float,
    num_noise_bins: int
) -> npt.NDArray[np.float64]:
    """Narrow-band noise around broad band signal for multiple spectra."""
    idx_signal = int(round(f_signal * num_samples / samplerate))
    df = samplerate / num_samples
    noise_bins = pdpoae_noise_bins(
        idx_signal,
        df,
        signal_bw,
        y.shape[1],
        num_noise_bins=num_noise_bins
    )
    return math.rms_2d(y[:, noise_bins], axis=1)
