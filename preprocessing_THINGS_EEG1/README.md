# THINGS EEG1 - EEG Preprocessing

## Overview

Preprocessed dataset for visual stimulus decoding from EEG signals.

- Participants: 16
- Retained epochs: 336,128
- EEG channels: 62
- Sampling frequency: 250 Hz
- Samples per epoch: 151
- Time window: -100 ms to +500 ms

## Preprocessing pipeline

1. Channel harmonization
2. Band-pass filtering (0.1-40 Hz)
3. Common average referencing (CAR)
4. Resampling to 250 Hz
5. EEG-stimulus synchronization
6. Epoch segmentation
7. Baseline correction (-100 to 0 ms)
8. Peak-to-peak artifact rejection (150 microvolts)

No ICA was applied.

## Retained participants

sub-02, sub-03, sub-04, sub-05,
sub-07, sub-08, sub-09, sub-10,
sub-14, sub-16, sub-21, sub-22,
sub-24, sub-26, sub-28, sub-30.

## Data download

Preprocessed FIF and CSV files:
Data files are available in the data/ directory.
Git LFS is required. Run git lfs pull after cloning.

## Loading the data

```python
from load_epochs import load_epochs

X_train, metadata_train = load_epochs(
    data_dir="data",
    subject_id="sub-02",
    split="train"
)

X_test, metadata_test = load_epochs(
    data_dir="data",
    subject_id="sub-02",
    split="test"
)
```

Output shape: (N, 62, 151).
EEG amplitudes are expressed in volts (float32).

## Important notes

- The official training/test split is preserved.
- Consecutive epochs overlap in time.
- Validation should use sequence-based splits
  and account for temporal overlap.
- Artifact rejection rates vary across participants.
- Sub-16 has a rejection rate of 46.11%.
- Residual artifacts may remain.
- The loading script was validated on sub-02 test data.
- This dataset is intended for prototyping before
  using our own EEG recordings.

## Dataset source

THINGS EEG1 - OpenNeuro ds003825
https://openneuro.org/datasets/ds003825

## Author

Mohamed Naceur Kaboudi