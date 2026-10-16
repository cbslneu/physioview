import numpy as np
import warnings
from numpy.typing import ArrayLike
from typing import Callable, Optional, Union
from scipy.signal import butter, cheby2, detrend, filtfilt, find_peaks, firwin, \
    freqz, kaiser_beta, windows
from scipy.ndimage import uniform_filter1d

# ============================== PPG Filters =================================
class Filters:
    """
    A class for filtering raw photoplethysmography (PPG) data.

    Parameters/Attributes
    ---------------------
    fs : int
        The sampling rate of the PPG signal.
    """
    def __init__(self, fs: int):
        """
        Initialize the Filters object.

        Parameters
        ----------
        fs : int
            The sampling rate of the PPG signal.
        """
        self.fs = fs

    def baseline_wander(
        self,
        signal: np.ndarray,
        cutoff: float = 0.5,
        order: int = 2
    ) -> np.ndarray:
        """
        Apply a high-pass filter to remove baseline wander from PPG data.

        Parameters
        ----------
        signal : array_like
            An array containing the input PPG signal to be filtered.
        cutoff : float
            The cut-off frequency at which frequencies below this value
            in the PPG signal are attenuated; by default, 0.5 Hz.
        order : int
            The filter order, i.e., the number of samples required to
            produce the desired filtered output; by default, 2.
        """
        nyquist = 0.5 * self.fs
        highcut = cutoff / nyquist
        b, a = butter(order, highcut, btype = 'high', analog = False)
        filtered = filtfilt(b, a, signal)
        return filtered

    def moving_average(
        self,
        signal: np.ndarray,
        window_len: int
    ) -> np.ndarray:
        """
        Smooth a PPG signal using a moving average filter.

        Parameters
        ----------
        signal : array_like
            An array containing the input PPG signal to be filtered.
        window_len : int
            The size of the moving average window, in samples.

        Returns
        -------
        filtered : array_like
            An array containing the filtered PPG signal.
        """
        kernel = np.ones(window_len) / window_len
        filtered = np.convolve(signal, kernel, mode = 'same')
        return filtered

    def filter_signal(
        self,
        signal: np.ndarray,
        lowcut: float = 0.5,
        highcut: float = 10,
        order: int = 4,
        window_len: float = 0.5
    ) -> np.ndarray:
        """
        Filter out baseline drift, motion artifact, and powerline
        interference from PPG data and smooth out the signal for further
        processing.

        Parameters
        ----------
        signal : array_like
            An array containing the input PPG signal to be filtered.
        lowcut : int, float
            The cut-off frequency at which frequencies below this value in the
            signal are attenuated; by default, 0.5 Hz.
        highcut : int, float
            The cut-off frequency at which frequencies above this value in the
            signal are attenuated; by default, 10 Hz.
        order : int
            The filter order, i.e., the number of samples required to
            produce the desired filtered output; by default, 4.
        window_len : int
            The size of the moving average window, in seconds.

        Returns
        -------
        filtered : array_like
            An array containing the filtered PPG data.

        References
        ----------
        Liang, Y., Elgendi, M., Chen, Z., et al. (2018). An optimal filter for
        short photoplethysmogram signals. Scientific Data, 5, 180076.

        Notes
        -----
        This function uses a 4th-order Chebyshev Type II filter according to
        results of the study by Liang et al. (2018) and a moving average
        filter using convolution. This is the default filter used in the
        Heartview Dashboard.
        """
        nyquist = 0.5 * self.fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = cheby2(order, 20, Wn = [low, high], btype = 'bandpass')
        filtered = filtfilt(b, a, signal)
        filtered_smoothed = self.moving_average(filtered, int(self.fs * window_len))
        return filtered_smoothed

    # Charlton et al. (2025) filter specifications, hard-coded in
    # ppg-beats/functions/assess_beat_detectors.m (lines 163-172). Because
    # amplitudes are given as [1, 0], 'Fstop' is the passband edge and
    # 'Fpass' is the stopband edge.
    CHARLTON_ELIM_HIGH_FREQS = {
        'Fstop': 6.93, 'Fpass': 10.0, 'Dpass': 0.05, 'Dstop': 0.01}
    CHARLTON_ELIM_LOW_FREQS = {
        'Fstop': 0.60, 'Fpass': 1.02, 'Dpass': 0.05, 'Dstop': 0.01}
    _CHARLTON_TUKEY_EDGE_DUR = 0.5  # seconds, from elim_vlfs

    def charlton_bandpass(
        self,
        signal: ArrayLike,
        highpass_stop: float = CHARLTON_ELIM_LOW_FREQS['Fstop'],
        highpass_pass: float = CHARLTON_ELIM_LOW_FREQS['Fpass'],
        lowpass_pass: float = CHARLTON_ELIM_HIGH_FREQS['Fstop'],
        lowpass_stop: float = CHARLTON_ELIM_HIGH_FREQS['Fpass'],
        rs: float = 40,
        verbose: bool = True,
        apply_ma: bool = True,
        ma_window: float = 0.25
    ) -> np.ndarray:
        """
        Band-pass filter PPG data using the ppg-beats benchmarking pipeline
        by Charlton et al. (2025).

        Parameters
        ----------
        signal : array_like
            An array containing the input PPG signal to be filtered.
            Non-finite samples are replaced with the mean of the finite
            samples.
        highpass_stop : float, optional
            The stopband edge of the high-pass filter, in Hz, below which
            frequencies are attenuated; by default, 0.60 Hz.
        highpass_pass : float, optional
            The passband edge of the high-pass filter, in Hz, above which
            frequencies are kept; by default, 1.02 Hz.
        lowpass_pass : float, optional
            The passband edge of the low-pass filter, in Hz, below which
            frequencies are kept; by default, 6.93 Hz.
        lowpass_stop : float, optional
            The stopband edge of the low-pass filter, in Hz, above which
            frequencies are attenuated; by default, 10 Hz.
        rs : float, optional
            The stopband attenuation of both filters, in dB; by default,
            40 dB. Since Kaiser window FIR filters have equal passband and
            stopband ripple, this also sets the passband ripple.
        verbose : bool, optional
            Whether to emit a `RuntimeWarning` when a filtering stage is
            skipped; by default, True. The MATLAB source skips stages
            silently, which is easy to miss.
        apply_ma : bool, optional
            Whether to smooth the filtered signal with a moving average
            filter; by default, False.
        ma_window : float, optional
            The size of the moving average window, in seconds; by default,
            0.5 seconds.

        Returns
        -------
        filtered : array_like
            An array containing the filtered PPG signal, with the same length
            as the input.

        Notes
        -----
        This method is ported from `preprocess_ppg_signal.m` in the ppg-beats
        toolbox, with filter specifications taken from
        `assess_beat_detectors.m`, the script that ran the benchmarking
        reported in Charlton et al. (2025). It applies two linear-phase FIR
        filters, each designed with the Kaiser window method and applied
        with zero phase using `filtfilt()`:

        1. A low-pass filter that removes high frequencies.
        2. A second low-pass filter applied to a Tukey-tapered copy of the
           signal, which is then subtracted from the untapered signal to
           remove low frequencies (i.e., high-pass by spectral inversion).

        Nominal vs. measured response:
            The paper describes the passband as 0.67-8.00 Hz, but these are
            measured -3 dB points, not design parameters. Measuring the
            assembled filter (see `_charlton_describe_response()`) gives a
            low-pass -3 dB point of 8.02 Hz. The effective high-pass -3 dB
            point, accounting for `filtfilt()` squaring the magnitude
            response (i.e., 1 - |H_lp|^2), is ~0.80 Hz (0.75 Hz for the
            single-pass design alone). The practical effect is mild extra
            attenuation of the fundamental at low heart rates, with pulse
            harmonics and peak/trough morphology largely unaffected.

        Why the low-pass stage matters:
            The MSPTDfast beat detector decimates the filtered signal to
            ~20 Hz by sample-picking with no anti-aliasing filter of its own.
            The low-pass stopband edge is set to exactly 10 Hz (the Nyquist
            frequency of the decimated signal) with 40 dB attenuation;
            skipping this stage lets out-of-band energy fold into the cardiac
            band and create spurious scalogram maxima.

        Behaviors reproduced from the MATLAB source:
            - Non-finite samples are replaced with the mean of the finite
              samples instead of raising an error.
            - The low-pass stage is skipped if its stopband edge is at or
              above the Nyquist frequency. If the signal is too short for
              `filtfilt()`, the transition band is widened up to 4 times.
            - The high-pass stage has no such retry and returns the signal
              unchanged if it is not longer than 3 times the filter order,
              i.e., ~16 seconds at any sampling rate (see
              `_charlton_min_duration_for_highpass()`).
            - The Tukey taper is applied to the copy that is low-pass
              filtered, but the result is subtracted from the untapered
              signal. At the edges, the taper drives the filtered copy toward
              zero, so low frequencies are not fully removed near the start
              and end of the signal: >10% remains in the first and last
              ~0.5 seconds, and >1% in the first and last ~2.5 seconds.

        Differences from the MATLAB source:
            - The mean of the signal is subtracted before filtering, so the
              edges do not also keep part of the signal's DC offset. Since the
              filter is linear, this only changes the output where the filter
              does not fully remove the offset: near the edges, and
              throughout signals too short for the high-pass stage. With a
              large offset, the MATLAB behavior leaves steps at the edges
              that cause beats to be missed in the first and last few
              seconds of a recording.

        References
        ----------
        Charlton, P. H., Arguello-Prada, E. J., Mant, J., & Kyriacou, P. A.
        (2025). The MSPTDfast photoplethysmography beat detection algorithm:
        Design, benchmarking, and open-source distribution. Physiological
        Measurement, 46(3), 035002. https://doi.org/10.1088/1361-6579/adb89e
        """
        signal = np.asarray(signal, dtype = float)
        if signal.ndim != 1:
            raise ValueError(
                f'Expected a 1-D signal, got shape {signal.shape}.')
        if len(signal) == 0:
            raise ValueError('Signal is empty.')

        if not 0 < highpass_stop < highpass_pass:
            raise ValueError(
                'The high-pass stopband edge must be positive and below the '
                'high-pass passband edge.')
        if not 0 < lowpass_pass < lowpass_stop:
            raise ValueError(
                'The low-pass passband edge must be positive and below the '
                'low-pass stopband edge.')
        if rs <= 0:
            raise ValueError('The stopband attenuation must be positive.')

        # Build the filter specifications in the MATLAB source's format, in
        # which 'Fstop' is the passband edge and 'Fpass' is the stopband edge
        # of each low-pass design. Only the smaller of 'Dpass' and 'Dstop'
        # affects the design, so both are set from the attenuation.
        dev = 10 ** (-rs / 20)
        high = {'Fstop': lowpass_pass, 'Fpass': lowpass_stop,
                'Dpass': dev, 'Dstop': dev}
        low = {'Fstop': highpass_stop, 'Fpass': highpass_pass,
               'Dpass': dev, 'Dstop': dev}

        # Remove the DC offset, which the high-pass stage leaves at the edges
        filtered = self._fill_nans(signal)
        filtered = filtered - filtered.mean()
        filtered = self._charlton_elim_vhfs(filtered, high, verbose)
        filtered = self._charlton_elim_vlfs(filtered, low, verbose)
        if apply_ma:
            filtered = self.moving_average(
                filtered, int(ma_window * self.fs))
        return filtered

    def _charlton_min_duration_for_highpass(
        self,
        spec: Optional[dict] = None
    ) -> float:
        """Get the shortest signal duration, in seconds, that receives the
        Charlton high-pass stage. This is ~16 seconds at any sampling rate,
        since the filter order scales with the sampling rate."""
        spec = self.CHARLTON_ELIM_LOW_FREQS if spec is None else spec
        _, order = self._charlton_kaiserord_fir1(spec)
        return 3 * (order + 1) / self.fs

    def _charlton_describe_response(self, n_freqs: int = 200000) -> dict:
        """Measure the -3 dB points (Hz) and filter orders of the assembled
        Charlton filter with its default specifications. The high-pass -3 dB
        point accounts for `filtfilt()` squaring the magnitude response
        before subtraction, i.e., 1 - |H_lp|^2."""
        freqs = np.linspace(1e-6, self.fs / 2.0, n_freqs)
        w = 2 * np.pi * freqs / self.fs
        target = 1.0 / np.sqrt(2.0)

        def __minus_3db(magnitude: np.ndarray) -> float:
            return float(freqs[np.argmin(np.abs(magnitude - target))])

        vhf_taps, vhf_order = self._charlton_kaiserord_fir1(
            self.CHARLTON_ELIM_HIGH_FREQS)
        _, h_vhf = freqz(vhf_taps, 1, worN = w)
        vlf_taps, vlf_order = self._charlton_kaiserord_fir1(
            self.CHARLTON_ELIM_LOW_FREQS)
        _, h_vlf = freqz(vlf_taps, 1, worN = w)

        return {
            'lowpass_minus3db_hz': __minus_3db(np.abs(h_vhf)),
            'highpass_minus3db_hz': __minus_3db(
                np.abs(1.0 - np.abs(h_vlf) ** 2)),
            'highpass_singlepass_minus3db_hz': __minus_3db(np.abs(h_vlf)),
            'lowpass_order': vhf_order,
            'highpass_order': vlf_order,
            'min_duration_for_highpass_s': 3 * len(vlf_taps) / self.fs,
        }

    def _charlton_kaiserord_fir1(self, spec: dict) -> tuple[np.ndarray, int]:
        """Design a low-pass FIR filter, reproducing MATLAB's `kaiserord()`
        and `fir1(N, Wn, 'low', kaiser(N + 1, beta))`. Like `kaiserord()`,
        this uses the smaller deviation for both bands, since a Kaiser window
        FIR filter has equal passband and stopband ripple (40 dB for
        Dstop = 0.01)."""
        deviation = min(spec['Dstop'], spec['Dpass'])
        atten_db = -20.0 * np.log10(deviation)
        beta = kaiser_beta(atten_db)

        # Get the filter order from the transition width (rad/sample)
        delta_w = 2.0 * np.pi * (spec['Fpass'] - spec['Fstop']) / self.fs
        order = max(int(np.ceil((atten_db - 7.95) / (2.285 * delta_w))), 1)

        # Set the cutoff at the middle of the transition band (-6 dB point),
        # as `fir1()` does
        cutoff = (spec['Fstop'] + spec['Fpass']) / 2.0
        taps = firwin(order + 1, cutoff, window = ('kaiser', beta),
                      pass_zero = True, scale = True, fs = self.fs)
        return taps, order

    def _charlton_elim_vhfs(
        self,
        signal: np.ndarray,
        spec: dict,
        verbose: bool
    ) -> np.ndarray:
        """Apply the Charlton low-pass stage to eliminate very high
        frequencies."""
        spec = dict(spec)

        # Skip if the sampling rate is too low for the stopband edge
        if spec['Fpass'] / (self.fs / 2.0) >= 1.0:
            if verbose:
                warnings.warn(
                    f'Sampling rate {self.fs} Hz is too low for the '
                    f'{spec["Fpass"]} Hz stopband edge; skipping '
                    'high-frequency filtering.',
                    RuntimeWarning, stacklevel = 3)
            return signal

        # Widen the transition band up to 4 times if the signal is too short
        taps, order = self._charlton_kaiserord_fir1(spec)
        attempts = 0
        while attempts < 4 and len(signal) <= 3 * len(taps):
            spec['Fpass'] += 0.75 * (spec['Fpass'] - spec['Fstop'])
            taps, order = self._charlton_kaiserord_fir1(spec)
            attempts += 1

        if len(signal) <= 3 * len(taps):
            if verbose:
                warnings.warn(
                    "Couldn't perform high-frequency filtering: signal has "
                    f'{len(signal)} samples but needs more than '
                    f'{3 * len(taps)}.',
                    RuntimeWarning, stacklevel = 3)
            return signal

        return filtfilt(taps, [1.0], signal)

    def _charlton_elim_vlfs(
        self,
        signal: np.ndarray,
        spec: dict,
        verbose: bool
    ) -> np.ndarray:
        """Apply the Charlton high-pass stage by spectral inversion to
        eliminate very low frequencies. The signal is returned unchanged if
        it is too short."""
        taps, order = self._charlton_kaiserord_fir1(spec)
        if len(signal) <= 3 * len(taps):
            if verbose:
                warnings.warn(
                    f'Signal has {len(signal)} samples '
                    f'({len(signal) / self.fs:.1f} s) but the low-frequency '
                    f'filter needs more than {3 * len(taps)} '
                    f'({3 * len(taps) / self.fs:.1f} s). Returning the signal '
                    'without high-pass filtering; baseline wander has not '
                    'been removed.',
                    RuntimeWarning, stacklevel = 3)
            return signal

        # Apply a Tukey taper (0.5 s at each end) to limit edge effects
        prop_win = self._CHARLTON_TUKEY_EDGE_DUR * 2.0 / \
            ((len(signal) - 1) / self.fs)
        taper = windows.tukey(
            len(signal), alpha = float(np.clip(prop_win, 0.0, 1.0)))
        low_freq_content = filtfilt(taps, [1.0], signal * taper)

        # Subtract from the untapered signal, as the MATLAB source does
        return signal - low_freq_content

    def _fill_nans(self, signal: ArrayLike) -> np.ndarray:
        """Replace non-finite samples with the mean of the finite ones."""
        signal = np.array(signal, dtype = float, copy = True)
        bad = ~np.isfinite(signal)
        if bad.any():
            if bad.all():
                raise ValueError('Signal contains no finite samples.')
            signal[bad] = signal[~bad].mean()
        return signal

# ======================= PPG Beat Detection Methods =========================
class BeatDetectors:
    """
    A class for detecting beats in photoplethysmography (PPG) signals using
    popular algorithms.

    Parameters/Attributes
    ---------------------
    fs : int
        The sampling rate of the PPG signal.
    preprocessed : bool, optional
        Whether the input PPG data is pre-processed or not; by default,
        `True`. If `False`, the beat detection methods will pre-process the
        input data according to the original algorithms.

    Notes
    -----
    Both unfiltered and filtered PPG data may be passed as inputs to the
    beat detection functions. If unfiltered data is passed, the `preprocessed`
    parameter should be set to `False`, and the beat detection functions will
    pre-process the signal using the algorithm's original pre-processing
    procedures.
    """

    def __init__(self, fs: int, preprocessed: bool = True):
        """
        Initialize a BeatDetectors object.

        Parameters
        ----------
        fs : int
            The sampling rate of the PPG signal.
        preprocessed : bool, optional
            Whether the PPG signal is preprocessed or not; by default, `True`.
            If `False`, the beat detection methods will pre-process the
            input data according to the original algorithms.
        """
        self.fs = fs
        if not isinstance(preprocessed, bool):
            raise ValueError(
                'The `preprocessed` attribute must be True or False.')
        else:
            self.preprocessed = preprocessed

    def adaptive_threshold(
        self,
        signal: np.ndarray,
        ma_perc: float = 20
    ) -> np.ndarray:
        """
        Extract beat locations from PPG data with the adaptive thresholding
        algorithm in HeartPy by van Gent et al. (2019).

        Parameters
        ----------
        signal : array_like
            An array containing the PPG signal.
        ma_perc : float, optional
            The percentage with which to raise the moving average, used for
            fitting detection solutions to the data; by default, 20.

        Returns
        -------
        ppg_beats : array_like
            An array containing indices of PPG pulse onsets.

        Notes
        -----
        The original source code can be found in the HeartPy package at:
        https://github.com/paulvangentcom/heartrate_analysis_python.

        References
        ----------
        Van Gent, P., Farah, H., Van Nes, N., & Van Arem, B. (2019). HeartPy:
        A novel heart rate algorithm for the analysis of noisy signals.
        Transportation Research Part F: Traffic Psychology and Behaviour,
        66, 368-378.
        """
        if not self.preprocessed:
            filt = Filters(self.fs)
            signal = filt.filter_signal(signal)
        else:
            pass

        ma = self._moving_average(signal)
        rmean = np.array(ma)
        mn = np.mean(rmean / 100) * ma_perc
        ma = rmean + mn

        peaksx = np.where((signal > ma))[0]
        peaksy = signal.reset_index(drop=True).iloc[peaksx]
        peakedges = np.concatenate((np.array([0]),
                                    (np.where(np.diff(peaksx) > 1)[0]),
                                    np.array([len(peaksx)])))
        ppg_beats = []
        for i in range(0, len(peakedges) - 1):
            try:
                y_values = peaksy[peakedges[i]:peakedges[i + 1]].tolist()
                ppg_beats.append(
                    peaksx[peakedges[i] + y_values.index(max(y_values))])
            except:
                pass
        ppg_beats = np.asarray(ppg_beats).astype(int)
        return ppg_beats

    def erma(
        self,
        signal: np.ndarray,
        W1: float = 0.111,
        W2: float = 0.667,
        offset: float = 0.02,
        refractory: float = 0.3
    ) -> np.ndarray:
        """
        Extract beat locations from PPG data based on the Elgendi et al.
        (2013) algorithm using event-related moving averages and dynamic
        thresholding.

        Parameters
        ----------
        signal : array_like
            An array containing the PPG signal.
        W1 : float, optional
            The window size for peak detection in seconds; by default 111 ms.
        W2 : float, optional
            The window size for beat detection in seconds; by default, 667 ms.
        offset : float, optional
            Offset duration adjustment; by default, 20 ms.
        refractory : float, optional
            Refractory period to avoid double detection of the same beat
            (i.e., the minimum delay between consecutive systolic peaks); by
            default, 300 ms.

        Returns
        -------
        ppg_beats : array_like
            An array containing indices of PPG pulse onsets.

        References
        ----------
        Elgendi, M., Norton, I., Brearley, M., Abbott, D., & Schuurmans, D.
        (2013). Systolic peak detection in acceleration photoplethysmograms
        measured from emergency responders in tropical conditions. PLoS ONE,
        8(10), e76585.
        """

        if not self.preprocessed:
            signal = self._bandpass_filter(signal)
        else:
            pass

        signal_copy = np.copy(signal)

        # Clipping and squaring
        squared = np.maximum(signal_copy, 0) ** 2

        # Calculate peak and beat detection thresholds
        ma_kernel_peak = int(np.rint(W1 * self.fs))
        ma_kernel_beat = int(np.rint(W2 * self.fs))
        filt = Filters(self.fs)
        ma_peak = filt.moving_average(squared, ma_kernel_peak)
        ma_beat = filt.moving_average(squared, ma_kernel_beat)

        # Calculate threshold value
        thr1 = ma_beat + offset * np.mean(squared)

        # Identify start and end of PPG waves
        waves = ma_peak > thr1
        beg_waves = np.where(np.logical_and(~waves[:-1], waves[1:]))[0]
        end_waves = np.where(np.logical_and(waves[:-1], ~waves[1:]))[0]
        end_waves = end_waves[end_waves > beg_waves[0]]

        # Set duration criteria for peaks
        min_len = int(np.rint(W1 * self.fs))
        min_delay = int(np.rint(refractory * self.fs))

        # Identify systolic peaks within waves
        ppg_beats = [0]
        for beg, end in zip(beg_waves, end_waves):
            len_wave = end - beg
            # If the PPG wave is wider than the minimum duration
            if len_wave >= min_len:
                data = signal_copy[beg:end]
                local_max, props = find_peaks(data, prominence = (None, None))
                if local_max.size > 0:
                    peak = beg + local_max[np.argmax(props['prominences'])]
                    # If the IBI is greater than the refractory period
                    if peak - ppg_beats[-1] > min_delay:
                        ppg_beats.append(peak)

        ppg_beats.pop(0)
        ppg_beats = np.array(ppg_beats, dtype = 'int')
        return ppg_beats

    # MSPTDfast (v.2) settings from msptdfastv2_beat_detector.m in ppg-beats
    _MSPTD_WIN_OVERLAP = 0.2  # proportion of overlap between windows
    _MSPTD_DS_FREQ = 20       # Hz, target rate for downsampling
    _MSPTD_MIN_HR = 30        # bpm, lowest plausible heart rate

    def msptdfast(
        self,
        signal: ArrayLike,
        win_dur: float = 6,
        return_onsets: bool = False
    ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """
        Extract pulse locations from PPG data with the MSPTDfast (v.2)
        algorithm by Charlton et al. (2025).

        Parameters
        ----------
        signal : array_like
            An array containing the PPG signal.
        win_dur : float, optional
            The duration of the windows in which beats are detected, in
            seconds; by default, 6 seconds (MSPTDfast v.2). Use 8 seconds for
            MSPTDfast (v.1).
        return_onsets : bool, optional
            Whether to also return the indices of PPG pulse onsets; by
            default, False.

        Returns
        -------
        ppg_beats : array_like
            An array containing indices of PPG systolic peaks.
        ppg_onsets : array_like
            An array containing indices of PPG pulse onsets (troughs). Only
            returned if `return_onsets` is True.

        Notes
        -----
        This method is ported from `msptdfastv2_beat_detector.m` in the
        ppg-beats toolbox. MSPTDfast is a faster version of the multi-scale
        peak and trough detection (MSPTD) algorithm by Bishop and Ercole
        (2018). The signal is split into windows overlapping by 20%, and
        each window is downsampled to ~20 Hz. Peaks (troughs) are samples
        that are local maxima (minima) at every scale of a local maxima
        scalogram, from the smallest scale up to the scale with the most
        local maxima (minima), considering only scales that correspond to a
        plausible heart rate (30 bpm or higher). Each detection is then
        refined to the highest (lowest) sample of the full-rate signal within
        a tolerance (50 ms at the default downsampled rate).

        If `preprocessed` is False, the signal is first filtered with
        `Filters.charlton_bandpass()`, the preprocessing used in the
        benchmarking by Charlton et al. (2025).

        Differences from the MATLAB source:
            - Downsampled indices are mapped back to the samples they were
              taken from. The MATLAB source maps them `ds_factor - 1` samples
              later, which can move a detection outside the refinement
              tolerance at high sampling rates.
            - Refinement is limited to the bounds of the window, where the
              MATLAB source would raise an indexing error.

        References
        ----------
        Bishop, S. M., & Ercole, A. (2018). Multi-scale peak and trough
        detection optimised for periodic and quasi-periodic neuroscience
        data. In Intracranial Pressure and Neuromonitoring XVI (pp. 189-195).
        Springer.

        Charlton, P. H., Arguello-Prada, E. J., Mant, J., & Kyriacou, P. A.
        (2025). The MSPTDfast photoplethysmography beat detection algorithm:
        Design, benchmarking, and open-source distribution. Physiological
        Measurement, 46(3), 035002. https://doi.org/10.1088/1361-6579/adb89e
        """
        if not self.preprocessed:
            signal = Filters(self.fs).charlton_bandpass(signal)
        signal = np.asarray(signal, dtype = float)

        # Downsample to ~20 Hz if the sampling rate is higher
        ds_factor = max(int(self.fs // self._MSPTD_DS_FREQ), 1)
        ds_fs = self.fs / ds_factor

        # Set the tolerance for refining detections at the full rate
        if ds_fs < 10:
            tol_dur = 0.2
        elif ds_fs < 20:
            tol_dur = 0.1
        else:
            tol_dur = 0.05
        tol = int(np.ceil(self.fs * tol_dur))

        # Detect peaks and onsets in each window
        peaks, onsets = [], []
        n_win = int(round(win_dur * self.fs))
        for start, stop in self._msptd_windows(len(signal), n_win):
            win = signal[start:stop]
            win_peaks, win_onsets = self._msptd_detect(win[::ds_factor], ds_fs)
            peaks.append(start + self._msptd_refine(
                win_peaks * ds_factor, win, tol, np.argmax))
            onsets.append(start + self._msptd_refine(
                win_onsets * ds_factor, win, tol, np.argmin))

        ppg_beats = np.unique(np.concatenate(peaks)).astype(int)
        if return_onsets:
            ppg_onsets = np.unique(np.concatenate(onsets)).astype(int)
            return ppg_beats, ppg_onsets
        return ppg_beats

    def _msptd_windows(
        self,
        n_samples: int,
        n_win: int
    ) -> list[tuple[int, int]]:
        """Get the (start, stop) indices of MSPTDfast's overlapping windows.
        As in the original MATLAB source, each window spans `n_win + 1` samples
        and a final window is aligned to the end of the signal if needed."""
        if n_samples <= n_win:
            return [(0, n_samples)]
        offset = int(round(n_win * (1 - self._MSPTD_WIN_OVERLAP)))
        windows = [(start, start + n_win + 1)
                   for start in range(0, n_samples - n_win, offset)]
        if windows[-1][1] < n_samples:
            windows.append((n_samples - n_win - 1, n_samples))
        return windows

    def _msptd_detect(
        self,
        signal: np.ndarray,
        fs: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Detect peaks and onsets in a (downsampled) window of a PPG signal
        using local maxima and minima scalograms."""
        n = len(signal)
        max_len = int(np.ceil(n / 2)) - 1
        scales = np.arange(1, max_len + 1)

        # Only use scales corresponding to plausible heart rates
        scale_freqs = (max_len / scales) / (n / fs)  # Hz
        plausible = np.flatnonzero(scale_freqs >= self._MSPTD_MIN_HR / 60)
        if plausible.size == 0:
            return np.array([], dtype = int), np.array([], dtype = int)
        first_scale, max_scale = plausible[0], plausible[-1] + 1

        x = detrend(signal, type = 'linear')
        detections = []
        for lms in (self._msptd_scalogram(x, max_scale, np.greater),
                    self._msptd_scalogram(x, max_scale, np.less)):
            # Keep samples that are extrema at every scale up to the scale
            # with the most extrema
            best_scale = np.argmax(lms.sum(axis = 1))
            detections.append(np.flatnonzero(
                lms[first_scale:best_scale + 1].all(axis = 0)))
        peaks, onsets = detections
        return peaks, onsets

    def _msptd_scalogram(
        self,
        x: np.ndarray,
        max_scale: int,
        compare: Callable[[np.ndarray, np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """Compute a local maxima (`np.greater`) or minima (`np.less`)
        scalogram, where element [k - 1, i] is True if x[i] is greater (less)
        than both x[i - k] and x[i + k]."""
        n = len(x)
        lms = np.zeros((max_scale, n), dtype = bool)
        for k in range(1, max_scale + 1):
            mid = x[k:n - k]
            lms[k - 1, k:n - k] = compare(mid, x[:n - 2 * k]) & \
                compare(mid, x[2 * k:])
        return lms

    def _msptd_refine(
        self,
        ix: np.ndarray,
        signal: np.ndarray,
        tol: int,
        locate: Callable[[np.ndarray], int]
    ) -> np.ndarray:
        """Move each index to the highest (`np.argmax`) or lowest
        (`np.argmin`) sample of the signal within `tol` samples."""
        lo = np.maximum(ix - tol, 0)
        hi = np.minimum(ix + tol + 1, len(signal))
        return np.array([l + locate(signal[l:h]) for l, h in zip(lo, hi)],
                        dtype = int)

    def _bandpass_filter(
        self,
        signal: np.ndarray,
        lowcut: float = 0.5,
        highcut: float = 8,
        order: int = 2
    ) -> np.ndarray:
        """A second-order bandpass filter to remove baseline wander from
        a PPG signal in the pre-processing procedure of the Elgendi et al.
        (2013) beat detection algorithm. All filter parameters are set as
        default values according to algorithm."""
        nyquist_freq = 0.5 * self.fs
        low = lowcut / nyquist_freq
        high = highcut / nyquist_freq
        b, a = butter(order, [low, high], btype = 'band', analog = False)
        filtered = filtfilt(b, a, signal)
        return filtered

    def _moving_average(
        self,
        signal: np.ndarray,
        window_len: float = 0.75
    ) -> np.ndarray:
        """Compute the moving average of a signal in the van Gent et al.
        (2019) beat detection algorithm. The window length is set by default
        to 0.75 according to the algorithm."""
        ma = uniform_filter1d(np.asarray(signal, dtype = 'float'),
                              size = int(window_len * self.fs))
        return ma