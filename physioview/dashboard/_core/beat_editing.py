"""
Beat Editor and automated beat correction utilities for the Physioview
Dashboard.

This module provides functionality for both manual beat editing via the
external Beat Editor application and automated beat correction procedure.

All functions in this module are intended for internal use by the dashboard
and should not be called directly from external code.
"""

from typing import Optional, Tuple
from os import path
from physioview.pipeline import SQA
from physioview.physioview import compute_ibis
from requests import get as http_get
import numpy as np
import pandas as pd

# =============================== BEAT EDITOR ================================
def _check_beat_editor_status() -> bool:
    """Check whether the Beat Editor app is running."""
    try:
        response = http_get('http://localhost:3000', timeout = 5)
        return response.status_code == 200
    except:
        return False

def _create_beat_editor_file(
    data: pd.DataFrame,
    filename: str
) -> None:
    """Create a Beat Editor JSON file."""
    if 'Timestamp' in data.columns:
        data['Timestamp'] = pd.to_datetime(data['Timestamp'])
    for col in ['PPG', 'BVP', 'ECG']:
        if col in data.columns:
            data.rename(columns = {col: 'Signal'}, inplace = True)
            break
    if 'Filtered' in data.columns:
        data = data.drop(columns = ['Signal'])
    root_dir = '/'.join(path.dirname(path.abspath(__file__)).split('/')[:-2])
    target_dir = path.join(root_dir, 'beat-editor', 'data')
    file_path = path.join(target_dir, f"{filename}_edit.json")
    data.to_json(file_path, orient = 'records', lines = False)

def _map_beat_edits(
    edited_ix: np.ndarray,
    beat_editor_fs: int,
    target_fs: int,
) -> np.ndarray:
    """Map edited beat indices to another time grid."""
    scale = target_fs / beat_editor_fs
    mapped_edits_ix = np.rint(edited_ix * scale).astype(int)
    return mapped_edits_ix

def _remove_unusable_ibis(
    ibi: pd.DataFrame,
    unusable_ix: np.ndarray
) -> pd.DataFrame:
    """Remove the first IBI after each 'Unusable' portion, i.e., the IBI
    spanning the portion."""
    ibi = ibi.copy()
    if len(unusable_ix) == 0:
        return ibi
    unusable_ix = np.sort(unusable_ix)
    breaks = np.where(np.diff(unusable_ix) > 1)[0]
    ends = np.append(unusable_ix[breaks], unusable_ix[-1])
    valid_ix = ibi[~pd.isna(ibi['IBI'])].index.values
    pos = np.searchsorted(valid_ix, ends, side = 'right')
    ibi.loc[valid_ix[pos[pos < len(valid_ix)]], 'IBI'] = np.nan
    return ibi

def _identify_ectopic_beats(
    fs: int,
    beats_ix: np.ndarray,
    artifacts_ix: np.ndarray,
    unusable_ix: Optional[np.ndarray] = None
) -> np.ndarray:
    """Identify potential ectopic beats among the artifactual beats. Beats
    are split at any 'Unusable' portions so that no IBI spans one."""
    beats_ix = np.sort(np.asarray(beats_ix, dtype = int))
    if unusable_ix is not None and len(unusable_ix) > 0:
        n_unusable = np.searchsorted(
            np.sort(unusable_ix), beats_ix, side = 'right')
        breaks = np.flatnonzero(np.diff(n_unusable) > 0) + 1
        runs = np.split(beats_ix, breaks)
    else:
        runs = [beats_ix]
    sqa = SQA.Cardio(fs)
    ectopic_ix = np.concatenate([sqa.identify_ectopic(run) for run in runs])
    return np.intersect1d(ectopic_ix, artifacts_ix).astype(int)

def _flag_ectopic_beats(
    data: pd.DataFrame,
    fs: int
) -> pd.DataFrame:
    """Flag potential ectopic beats among the artifactual beats in an
    'Ectopic Beat' column, using the beats that the 'Artifact' column was
    identified from."""
    data = data.copy()
    beats_col = next((c for c in ('Auto Corrected Beat', 'Beat',
                                  'Original Beat') if c in data.columns), None)
    if beats_col is None or 'Artifact' not in data.columns:
        return data
    ectopic_ix = _identify_ectopic_beats(
        fs, data[data[beats_col] == 1].index.values,
        data[data['Artifact'] == 1].index.values)
    data['Ectopic Beat'] = np.nan
    data.loc[ectopic_ix, 'Ectopic Beat'] = 1
    return data

def _summarize_artifacts(
    signal: pd.DataFrame,
    fs: int,
    artifact_method: str,
    artifact_tol: float,
    edited: Optional[pd.DataFrame] = None
) -> list[Tuple[str, str]]:
    """Summarize the number and percentage of artifactual beats before and
    after any accepted auto-corrections and/or beat edits."""
    def __count(n_artifacts, n_beats):
        pct = (n_artifacts / n_beats) * 100 if n_beats else 0
        return f'{n_artifacts} of {n_beats} beats ({pct:.2f}%)'

    beats_col = next((c for c in ('Auto Corrected Beat', 'Beat')
                      if c in signal.columns), None)
    if beats_col is None or 'Artifact' not in signal.columns:
        return []
    beats_ix = signal[signal[beats_col] == 1].index.values
    n_artifacts = int((signal['Artifact'] == 1).sum())
    auto_corrected = 'Original Beat' in signal.columns
    if not auto_corrected and edited is None:
        return [('Total artifacts', __count(n_artifacts, len(beats_ix)))]

    summary = []
    if auto_corrected:
        # Re-identify artifacts in the original beats as in preprocessing
        orig_beats_ix = signal[signal['Original Beat'] == 1].index.values
        orig_artifacts_ix = SQA.Cardio(fs).identify_artifacts(
            orig_beats_ix, method = artifact_method, tol = artifact_tol)
        summary.append(('Total artifacts before correction',
                        __count(len(orig_artifacts_ix), len(orig_beats_ix))))
        summary.append(('Total artifacts after auto correction',
                        __count(n_artifacts, len(beats_ix))))
    else:
        summary.append(('Total artifacts before correction',
                        __count(n_artifacts, len(beats_ix))))
    if edited is not None:
        summary.append(('Total artifacts after editing', __count(
            int((edited['Artifact'] == 1).sum()),
            int((edited['Edited Beat'] == 1).sum()))))
    return summary

def _ectopic_ibi_ratios(
    beats_ix: np.ndarray,
    ectopic_ix: np.ndarray
) -> np.ndarray:
    """Compute the ratio of each ectopic beat's IBI to the preceding IBI."""
    beats_ix = np.sort(np.asarray(beats_ix, dtype = int))
    ibis = np.diff(beats_ix)  # ibis[k - 1] ends at beats_ix[k]
    pos = np.searchsorted(beats_ix, ectopic_ix)
    return ibis[pos - 1] / ibis[pos - 2]

def _ectopic_shorter_pct(
    beats_ix: np.ndarray,
    ectopic_ix: np.ndarray
) -> np.ndarray:
    """Compute how much shorter each ectopic beat's IBI is than the
    preceding IBI, as a percentage. Values are rounded up to one decimal
    place so that an IBI beyond the threshold never displays as it."""
    shorter = (1 - _ectopic_ibi_ratios(beats_ix, ectopic_ix)) * 1000
    return np.ceil(np.round(shorter, 6)) / 10

# ======================== AUTOMATED BEAT CORRECTION =========================
def _correct_beats(
    signal: pd.DataFrame,
    fs: int,
    beats_ix: np.ndarray,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Correct the beats in a signal."""
    signal = signal.copy()
    sqa = SQA.Cardio(fs)
    beats_ix_corrected, _, _, _, = sqa.correct_interval(
        beats_ix, print_estimated_hr = False)
    signal.loc[beats_ix_corrected, 'Corrected'] = 1
    ts_col = 'Timestamp' if 'Timestamp' in signal.columns else None
    ibi_corrected = compute_ibis(signal, fs, beats_ix_corrected, ts_col)
    return signal, beats_ix_corrected, ibi_corrected

def _accept_beat_corrections(
    signal: pd.DataFrame,
    fs: int,
    artifact_method: str,
    artifact_tol: float
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Accept the suggested automatic beat corrections in a signal."""
    signal = signal.copy()

    # Save original beat indices
    signal.loc[signal['Beat'] == 1, 'Original Beat'] = 1

    # Reset beat column
    signal['Beat'] = None

    # Update beat column with corrected beats
    signal.loc[signal['Corrected'] == 1, 'Beat'] = 1
    signal.drop(columns = ['Corrected'], inplace = True)

    # Update artifacts
    beats_ix = signal.loc[signal['Beat'] == 1].index.values
    sqa = SQA.Cardio(fs)
    artifacts_ix = sqa.identify_artifacts(
        beats_ix, method = artifact_method, tol = artifact_tol,
        initial_hr = 'auto')
    signal['Artifact'] = None
    signal.loc[artifacts_ix, 'Artifact'] = 1
    return signal, beats_ix, artifacts_ix

def _revert_beat_corrections(
    signal: pd.DataFrame,
    fs: int,
    artifact_method: str,
    artifact_tol: float
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Revert the beat corrections in a signal."""
    signal = signal.copy()
    signal['Beat'] = None
    signal.loc[signal['Original Beat'] == 1, 'Beat'] = 1
    beats_ix = signal.loc[signal['Beat'] == 1].index.values
    sqa = SQA.Cardio(fs)
    artifacts_ix = sqa.identify_artifacts(
        beats_ix, method = artifact_method, tol = artifact_tol,
        initial_hr = 'auto')
    signal['Artifact'] = None
    signal.loc[artifacts_ix, 'Artifact'] = 1
    return signal, beats_ix, artifacts_ix