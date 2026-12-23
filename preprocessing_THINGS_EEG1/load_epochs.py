
from pathlib import Path
import mne
import numpy as np
import pandas as pd


def load_epochs(data_dir, subject_id, split="train"):
    """Reconstruit les epochs EEG conservées pour un participant."""

    data_dir = Path(data_dir)

    if split not in ("train", "test"):
        raise ValueError("split doit être train ou test")

    raw = mne.io.read_raw_fif(
        data_dir / f"{subject_id}_preprocessed_raw.fif",
        preload=False,
        verbose=False
    )

    metadata = pd.read_csv(
        data_dir / f"{subject_id}_metadata.csv"
    )

    # Sélection des epochs conservées
    metadata = metadata[
        metadata["epoch_kept"] == True
    ].copy()

    # Respect de la séparation officielle train/test
    split_value = 0 if split == "train" else 1

    metadata = metadata[
        metadata["isteststim"] == split_value
    ].reset_index(drop=True)

    if metadata.empty:
        raise ValueError("Aucune epoch disponible pour ce split")

    # Reconstruction des événements EEG
    samples = metadata["eeg_sample"].to_numpy(dtype=int)

    events = np.column_stack([
        samples + raw.first_samp,
        np.zeros(len(samples), dtype=int),
        np.ones(len(samples), dtype=int)
    ])

    # Reconstruction et correction de baseline
    epochs = mne.Epochs(
        raw,
        events,
        event_id={"image": 1},
        tmin=-0.1,
        tmax=0.5,
        baseline=(-0.1, 0),
        metadata=metadata,
        preload=True,
        verbose=False
    )

    X = epochs.get_data().astype(np.float32)

    return X, epochs.metadata.reset_index(drop=True)
