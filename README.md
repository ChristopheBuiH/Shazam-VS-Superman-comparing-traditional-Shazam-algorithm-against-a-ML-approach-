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

All the Python scripts are in `src/`. Run them from this folder, as below. They find
`data/`, `splits/`, `queries/`, `results/` and `figures/` from their own location, so they
also work from any other folder.

```
python -m venv ..\.venv
..\.venv\Scripts\activate
pip install -r requirements.txt

python src/download_data.py    # FMA-small, FMA metadata and ESC-50 into data/ (about 8 GB of downloads)
python src/verify_data.py      # checks the contents, writes splits/fma_small_check.csv
python src/make_splits.py      # writes the song and noise lists to splits/ (seed 6314)
python src/segment_selector.py # prints a few clean/noisy training examples
python src/duplicate_check.py  # flags duplicate releases among the 1,000 songs (duplicate_check/, figures/duplicate_check/)
python src/duplicate_check.py --before-cleanup  # score histogram of the sample before the swaps
python src/plots.py            # draws the front end step by step (figures/front_end/)
python src/queries.py val      # validation queries: 5 per song x (clean, 10, 5, 0 dB) -> queries/val.csv
python src/evaluate.py shazam val  # Shazam baseline on the validation queries (results/, figures/shazam/)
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

python src/train.py run1 --epochs 60                # one night: 60 epochs x 328 batches, validation after every epoch
python src/train.py run2 --epochs 50 --snr-min -5   # same protocol, harder training noise (-5 to 10 dB)
python src/train.py run1 --resume                   # continue after an interruption
python src/plots_training.py results/cnn_runs/run1  # redraw a run's dashboard by hand
python src/plots_runs.py                            # slide figures comparing the runs and Shazam (figures/cnn_runs/)
python src/plots_cnn.py                             # explanatory figures of the model's components (figures/cnn/)
```

`model.py` is the encoder and projection head (Chang et al. 2021), `train.py` the training and
validation loop. Each run writes `results/cnn_runs/<name>/`: `config.json`, `steps.csv`, `epochs.csv`,
`train.log`, `dashboard.png`, `val_queries_best.csv` and `checkpoints/`. The checkpoints (`*.pt`,
about 1 GB per run) are not in git; the model kept so far is `results/cnn_runs/run1/checkpoints/best.pt`.

## Measuring both systems, tuning Shazam, and the validation analysis

`evaluate.py` measures any system the same way on a query set: recall@1, position accuracy and recall@5 per noise level (95% Wilson intervals), latency per query on the CPU, and index size. The evaluation split is refused: it is run once, at the end.

```
python src/queries.py val_hard               # harder set: the validation excerpts and noise at -5 and -10 dB
python src/evaluate.py shazam val            # Shazam with the frozen parameters (peak box ±2 x ±4)
python src/evaluate.py shazam_untuned val    # Shazam with its initial peak box (±5 x ±8)
python src/evaluate.py shazam val_hard       # any system on the harder set
python src/tune_shazam.py                    # the parameter sweep (results/shazam_tuning/tuning.csv)
python src/plots_tuning.py                   # sweep, latency, harder-query and noise-type figures
python src/plots_discussion.py               # training vs. the paper, chance matches, position errors (figures/discussion/)
python src/burstiness_test.py                # test 1: does bursty noise favour Shazam? (results/burstiness/)
```

In the DirectML environment (they load the CNN; `cnn_index.py` is its index and search):

```
python src/evaluate.py cnn val run1          # the CNN, best checkpoint of a run, 1 CPU thread
python src/evaluate.py cnn val run1 6        # same with 6 threads
python src/evaluate.py cnn val_hard run2     # on the harder set
python src/distractors.py                    # test 2: 0, 500 or 2,000 distractor songs added to the index (results/distractors/)
```

`distractors.py` picks 2,000 unused FMA-small tracks (`splits/distractors.csv`) and caches their fingerprints and embeddings in `data/cache/distractors/` (about 0.5 GB, not in git).

`features.py` is the front end shared by both systems: 8 kHz audio -> Hamming-windowed
STFT -> 256-band log-mel spectrogram (300-4000 Hz, 80 dB range), 256x32 for a 1 s segment.

To use the selector in code:

```python
from segment_selector import SegmentSelector

selector = SegmentSelector("train", seed=0)  # or "val"
pair = selector.sample()  # pair.clean, pair.noisy: 1 s at 8 kHz, plus where they came from
```
