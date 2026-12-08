"""Write prepared chunks to disk and, when the API exists, POST them."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

from rtp_prep.audio import PreparedChunk

log = logging.getLogger("rtp_prep")


def _safe(stream_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stream_id)


class FileSink:
    """WAV for listening, JSONL with the exact body the API will receive."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._wavs: dict[str, wave.Wave_write] = {}
        self._jsonl: dict[str, object] = {}

    def write(self, chunk: PreparedChunk) -> None:
        handle = self._jsonl.get(chunk.stream_id)
        if handle is None:
            path = self.directory / f"{_safe(chunk.stream_id)}.jsonl"
            handle = path.open("a", encoding="utf-8")
            self._jsonl[chunk.stream_id] = handle
        handle.write(json.dumps(chunk.api_body(), ensure_ascii=False) + "\n")
        handle.flush()
        if not chunk.pcm:
            return
        wav = self._wavs.get(chunk.stream_id)
        if wav is None:
            wav = wave.open(str(self.directory / f"{_safe(chunk.stream_id)}.wav"), "wb")
            wav.setnchannels(chunk.channels)
            wav.setsampwidth(2)
            wav.setframerate(chunk.sample_rate)
            self._wavs[chunk.stream_id] = wav
        wav.writeframes(chunk.pcm)

    def close_stream(self, stream_id: str) -> None:
        wav = self._wavs.pop(stream_id, None)
        if wav is not None:
            wav.close()
        handle = self._jsonl.pop(stream_id, None)
        if handle is not None:
            handle.close()

    def close(self) -> None:
        for stream_id in list(self._wavs):
            self.close_stream(stream_id)


class ApiSink:
    """POST each prepared chunk. A down API does not stop the RTP listener."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._queue: queue.Queue[dict[str, object] | None] = queue.Queue(maxsize=200)
        self._dropped = 0
        self._last_warn = 0.0
        self._thread = threading.Thread(target=self._run, name="gigaam-api", daemon=True)
        self._thread.start()

    def write(self, chunk: PreparedChunk) -> None:
        body = chunk.api_body()
        try:
            self._queue.put_nowait(body)
        except queue.Full:
            self._dropped += 1
            self._warn(f"очередь API переполнена, сброшено чанков: {self._dropped}")

    def close_stream(self, stream_id: str) -> None:
        return None

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2)

    def _run(self) -> None:
        while True:
            body = self._queue.get()
            if body is None:
                return
            data = json.dumps(body).encode("utf-8")
            request = urllib.request.Request(
                self.url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=2) as response:
                    response.read()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._warn(f"API {self.url} не принял чанк: {exc}")

    def _warn(self, message: str) -> None:
        now = time.monotonic()
        if now - self._last_warn >= 1:
            log.warning(message)
            self._last_warn = now


class Fanout:
    def __init__(self, sinks: list[object]) -> None:
        self.sinks = sinks

    def write(self, chunk: PreparedChunk) -> None:
        for sink in self.sinks:
            sink.write(chunk)

    def close_stream(self, stream_id: str) -> None:
        for sink in self.sinks:
            sink.close_stream(stream_id)

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()
