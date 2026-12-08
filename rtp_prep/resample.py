"""Streaming linear resampler. Phone audio is 8 kHz; the API contract is 16 kHz."""

from __future__ import annotations

import numpy as np


class StreamResampler:
    def __init__(self, source_rate: int, target_rate: int) -> None:
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rate must be positive")
        self.source_rate = source_rate
        self.target_rate = target_rate
        self._step = source_rate / target_rate
        self._samples = np.zeros(0, dtype=np.float64)
        self._origin = 0.0
        self._cursor = 0.0

    def push(self, pcm: np.ndarray) -> np.ndarray:
        if pcm.size == 0:
            return np.zeros(0, dtype=np.int16)
        self._samples = np.concatenate((self._samples, pcm.astype(np.float64)))
        return self._produce(flush=False)

    def flush(self) -> np.ndarray:
        return self._produce(flush=True)

    def _produce(self, flush: bool) -> np.ndarray:
        if self._samples.size == 0:
            return np.zeros(0, dtype=np.int16)

        last_index = self._origin + self._samples.size - 1
        limit = last_index if flush else last_index
        out: list[float] = []
        while (self._cursor <= limit) if flush else (self._cursor < last_index):
            relative = self._cursor - self._origin
            index = int(relative)
            fraction = relative - index
            left = self._samples[index]
            if index + 1 < self._samples.size:
                right = self._samples[index + 1]
                out.append(left + (right - left) * fraction)
            elif flush:
                out.append(left)
            else:
                break
            self._cursor += self._step

        keep_from = int(self._cursor - self._origin)
        if keep_from > 0:
            keep_from = min(keep_from, self._samples.size)
            self._samples = self._samples[keep_from:]
            self._origin += keep_from

        if not out:
            return np.zeros(0, dtype=np.int16)
        return np.clip(np.asarray(out, dtype=np.float64), -32768, 32767).astype(np.int16)
