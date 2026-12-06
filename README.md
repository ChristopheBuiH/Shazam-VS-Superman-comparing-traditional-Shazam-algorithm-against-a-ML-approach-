# Shazam-VS-Superman-comparing-traditional-Shazam-algorithm-against-a-ML-approach-
---
# Project Presentation

The objective of this project is to compare 2 different methods used to identify a musical extract: the traditional
method that has been used by Shazam (Wang, 2003) and a neural approach (self-supervised contrastive model)
under simulated noisy conditions. While the traditional peak-based method is efficient and well-established, recent
research has shown that a neural approach has significant robustness and flexibility (Chang et al., 2021) in regards to
alterations on the audio extract. This highlights the relevance and the stakes of this topic in an industrial context
(for instance PeakNetFP, Deezer, 2025). The task at hand is to build both systems and pit them against each other.








---

Implements section 2.5 of the report. Uses Python 3.13.

The virtual environment goes in the parent folder: inside this folder, pip's
files would go past the Windows 260-character path limit.

```
python -m venv ..\.venv
..\.venv\Scripts\activate
pip install -r requirements.txt

python download_data.py    # FMA-small, FMA metadata and ESC-50 into data/ (about 8 GB of downloads)
python verify_data.py      # checks the contents, writes splits/fma_small_check.csv
python make_splits.py      # writes the song and noise lists to splits/ (seed 6314)
python segment_selector.py # prints a few clean/noisy training examples
python duplicate_check.py  # flags duplicate releases among the 1,000 songs (duplicate_check/, figures/duplicate_check/)
python duplicate_check.py --before-cleanup  # score histogram of the sample before the swaps
python plots.py            # draws the front end step by step (figures/front_end/)
python queries.py val      # validation queries: 5 per song x (clean, 10, 5, 0 dB) -> queries/val.csv
python evaluate.py shazam val  # Shazam baseline on the validation queries (results/, figures/shazam/)
```

`data/` is not in git (see `.gitignore`): run `download_data.py` to get it.

Duplicates: `duplicate_check.py` lists suspicious pairs in `duplicate_check/flagged_pairs.csv`
with the audio of each pair. After listening, write a `verdict` per pair: `same`, `partial`,
`different` or `unsure` (rerunning the check keeps them). `make_splits.py` then swaps one track
of every `same`/`partial`/`unsure` pair (the copy in train if the other is in val or eval) and
every track by an artist in `EXCLUDED_ARTISTS` for the next unused track of the same genre,
and logs the swaps in `splits/excluded.csv`. Rerun `duplicate_check.py` afterwards to check
the replacements.

## Neural fingerprint (training on an AMD GPU)

Training uses DirectML, which needs Python 3.12, in a second environment, also in the parent folder:

```
py -3.12 -m venv ..\.venv-dml
..\.venv-dml\Scripts\activate
pip install -r requirements-dml.txt

python train.py run1 --epochs 60                # one night: 60 epochs x 328 batches, validation after every epoch
python train.py run2 --epochs 50 --snr-min -5   # same protocol, harder training noise (-5 to 10 dB)
python train.py run1 --resume                   # continue after an interruption
python plots_training.py results/cnn_runs/run1  # redraw a run's dashboard by hand
python plots_runs.py                            # slide figures comparing the runs and Shazam (figures/cnn_runs/)
python plots_cnn.py                             # explanatory figures of the model's components (figures/cnn/)
```

`model.py` is the encoder and projection head (Chang et al. 2021), `train.py` the training and
validation loop. Each run writes `results/cnn_runs/<name>/`: `config.json`, `steps.csv`, `epochs.csv`,
`train.log`, `dashboard.png`, `val_queries_best.csv` and `checkpoints/`. The checkpoints (`*.pt`,
about 1 GB per run) are not in git; the model kept so far is `results/cnn_runs/run1/checkpoints/best.pt`.

`features.py` is the front end shared by both systems: 8 kHz audio -> Hamming-windowed
STFT -> 256-band log-mel spectrogram (300-4000 Hz, 80 dB range), 256x32 for a 1 s segment.

To use the selector in code:

```python
from segment_selector import SegmentSelector

selector = SegmentSelector("train", seed=0)  # or "val"
pair = selector.sample()  # pair.clean, pair.noisy: 1 s at 8 kHz, plus where they came from
```
