"""Neural fingerprint index (Chang et al. 2021) with the same interface as ShazamIndex.

1. Index: every song is cut into 1 s segments every INDEX_HOP_S seconds; each
   segment's log-mel spectrogram (features.py) goes through the trained encoder
   (model.py) and gives one 128-d unit-length fingerprint.
2. Search (exact): the query's fingerprint is compared with every indexed
   fingerprint by dot product (= cosine similarity). A song's score is its best
   segment's similarity; that segment's start is the estimated position.

Same index and search as the validation in train.py, but run on the CPU, one
query at a time, so that latency is measured like Shazam's.
"""
import time
from pathlib import Path

import numpy as np
import torch

from features import SAMPLE_RATE, log_mel
from model import EMBEDDING_DIM, FingerprintEncoder

ROOT = Path(__file__).resolve().parents[1]
INDEX_HOP_S = 0.5  # as in the paper and in train.py
SEGMENT_SAMPLES = SAMPLE_RATE  # 1 s
EMBED_BATCH = 64


def checkpoint_path(run):
    return ROOT / "results" / "cnn_runs" / run / "checkpoints" / "best.pt"


class CnnIndex:
    stage_names = ("Front end (log-mel)", "Encoder (CNN)", "Search in the index")
    score_kind = "cosine"
    no_answer_score = -np.inf  # nearest-neighbour search always gives an answer

    def __init__(self, track_ids, audios, run="run1", threads=1):
        torch.set_num_threads(threads)
        checkpoint = torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)
        self.model = FingerprintEncoder()
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.run, self.epoch, self.threads = run, int(checkpoint["epoch"]), threads
        self.name = f"CNN ({run}, epoch {self.epoch})"
        self.model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

        self.track_ids = np.asarray(track_ids)
        hop = int(INDEX_HOP_S * SAMPLE_RATE)
        segments, songs, starts = [], [], []
        for song, audio in enumerate(audios):
            for start in range(0, len(audio) - SEGMENT_SAMPLES + 1, hop):
                segments.append(log_mel(audio[start : start + SEGMENT_SAMPLES]))
                songs.append(song)
                starts.append(start // hop)
        features = np.stack(segments)[:, None]
        with torch.no_grad():
            self.embeddings = torch.cat([self.model(torch.from_numpy(features[i : i + EMBED_BATCH]))
                                         for i in range(0, len(features), EMBED_BATCH)]).numpy()
        # Stored per segment, like Shazam's (hash, song, time): fingerprint, song, start (in hops).
        self.songs = np.asarray(songs, np.uint16)
        self.starts = np.asarray(starts, np.uint16)
        # Segment numbers of each song in a (songs, most segments) table, -1 where a song is shorter.
        counts = np.bincount(self.songs, minlength=len(self.track_ids))
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        column = np.arange(counts.max())
        self._table = np.where(column < counts[:, None], offsets[:, None] + column, -1)
        self.segments_per_s = len(self.songs) / (sum(len(a) for a in audios) / SAMPLE_RATE)

    @property
    def memory_bytes(self):
        """Size of the index: one (fingerprint, song, start) entry per segment. The model's
        weights are a fixed cost, reported separately (model_bytes)."""
        return self.embeddings.nbytes + self.songs.nbytes + self.starts.nbytes

    def identify(self, audio):
        """Rank all songs for one query; same output as ShazamIndex.identify."""
        t0 = time.perf_counter()
        spectrogram = log_mel(audio)
        t1 = time.perf_counter()
        with torch.no_grad():
            query = self.model(torch.from_numpy(spectrogram[None, None])).numpy()[0]
        t2 = time.perf_counter()
        similarity = self.embeddings @ query
        per_song = np.where(self._table >= 0, similarity[self._table], -np.inf)
        best = per_song.argmax(axis=1)
        scores = per_song[np.arange(len(per_song)), best]
        ranking = np.argsort(-scores, kind="stable")
        t3 = time.perf_counter()
        start_s = self.starts[self._table[ranking, best[ranking]]] * INDEX_HOP_S
        return {
            "ranking": self.track_ids[ranking], "scores": scores[ranking], "start_s": start_s,
            "time_front_end_s": t1 - t0, "time_fingerprint_s": t2 - t1, "time_search_s": t3 - t2,
        }

    @property
    def settings(self):
        return {"run": self.run, "epoch": self.epoch, "INDEX_HOP_S": INDEX_HOP_S, "EMBEDDING_DIM": EMBEDDING_DIM,
                "threads": self.threads, "model_bytes": self.model_bytes, "segments_per_s": self.segments_per_s}
