"""Turn decoded phone audio into the chunks the GigaAM API will accept.

The model is not called here. Each chunk is already 16 kHz, mono, pcm_s16le.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np

from rtp_prep.g711 import decode_alaw, decode_ulaw
from rtp_prep.resample import StreamResampler
from rtp_prep.rtp import JitterBuffer, RtpPacket

API_SAMPLE_RATE = 16_000
API_CHANNELS = 1
API_ENCODING = "pcm_s16le"


@dataclass(frozen=True)
class Codec:
    name: str
    clock_rate: int
    channels: int


# Static payload types from RFC 3551. Dynamic types arrive via --map.
DEFAULT_CODECS: dict[int, Codec] = {
    0: Codec("pcmu", 8000, 1),
    8: Codec("pcma", 8000, 1),
    10: Codec("l16", 44100, 2),
    11: Codec("l16", 44100, 1),
}


@dataclass(frozen=True)
class PreparedChunk:
    stream_id: str
    source: str
    ssrc: int
    payload_type: int
    codec: str
    pts_ms: int
    duration_ms: int
    final: bool
    pcm: bytes
    sample_rate: int = API_SAMPLE_RATE
    channels: int = API_CHANNELS
    encoding: str = API_ENCODING

    def api_body(self) -> dict[str, object]:
        """JSON body the future GigaAM API receives. Audio is pcm_s16le, base64."""
        return {
            "stream_id": self.stream_id,
            "source": self.source,
            "ssrc": self.ssrc,
            "payload_type": self.payload_type,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "encoding": self.encoding,
            "pts_ms": self.pts_ms,
            "duration_ms": self.duration_ms,
            "final": self.final,
            "audio_b64": base64.b64encode(self.pcm).decode("ascii"),
        }


def parse_codec_map(items: list[str]) -> dict[int, Codec]:
    codecs = dict(DEFAULT_CODECS)
    for item in items:
        try:
            pt_text, spec = item.split("=", 1)
            parts = spec.split("/")
            name = parts[0].lower()
            rate = int(parts[1])
            channels = int(parts[2]) if len(parts) > 2 else 1
            payload_type = int(pt_text)
        except (ValueError, IndexError) as exc:
            raise ValueError(
                f"codec map {item!r} must look like 96=l16/16000/1"
            ) from exc
        if name not in {"pcmu", "pcma", "l16"}:
            raise ValueError(f"unsupported codec {name!r} in {item!r}")
        if not 0 <= payload_type <= 127:
            raise ValueError(f"payload type out of range in {item!r}")
        codecs[payload_type] = Codec(name, rate, channels)
    return codecs


def decode_payload(codec: Codec, payload: bytes) -> np.ndarray:
    """Payload → mono int16 at codec.clock_rate. One sample per RTP timestamp tick."""
    if codec.name == "pcmu":
        return decode_ulaw(payload)
    if codec.name == "pcma":
        return decode_alaw(payload)
    if codec.name != "l16":
        raise ValueError(codec.name)

    usable = len(payload) - (len(payload) % (2 * codec.channels))
    if usable == 0:
        return np.zeros(0, dtype=np.int16)
    samples = np.frombuffer(payload[:usable], dtype=">i2").astype(np.int16)
    if codec.channels == 1:
        return samples
    paired = samples.reshape(-1, codec.channels).astype(np.int32)
    return (paired.mean(axis=1)).astype(np.int16)


class _Chunker:
    def __init__(self, chunk_samples: int) -> None:
        self.chunk_samples = chunk_samples
        self._buf = np.zeros(0, dtype=np.int16)
        self.emitted = 0

    def push(self, pcm: np.ndarray) -> list[tuple[int, bytes]]:
        if pcm.size:
            self._buf = np.concatenate((self._buf, pcm))
        ready: list[tuple[int, bytes]] = []
        while self._buf.size >= self.chunk_samples:
            piece = self._buf[: self.chunk_samples]
            self._buf = self._buf[self.chunk_samples :]
            ready.append(self._take(piece))
        return ready

    def flush(self) -> tuple[int, bytes] | None:
        if self._buf.size == 0:
            return None
        piece = self._buf
        self._buf = np.zeros(0, dtype=np.int16)
        return self._take(piece)

    def _take(self, piece: np.ndarray) -> tuple[int, bytes]:
        pts_ms = self.emitted * 1000 // API_SAMPLE_RATE
        self.emitted += int(piece.size)
        return pts_ms, piece.astype("<i2", copy=False).tobytes()


class StreamAssembler:
    """One RTP SSRC: reorder, decode, resample to 16 kHz, cut API chunks."""

    def __init__(
        self,
        stream_id: str,
        source: str,
        ssrc: int,
        payload_type: int,
        codec: Codec,
        chunk_ms: int,
        jitter_packets: int,
    ) -> None:
        self.stream_id = stream_id
        self.source = source
        self.ssrc = ssrc
        self.payload_type = payload_type
        self.codec = codec
        self._jitter = JitterBuffer(jitter_packets)
        self._resampler = StreamResampler(codec.clock_rate, API_SAMPLE_RATE)
        chunk_samples = API_SAMPLE_RATE * chunk_ms // 1000
        if chunk_samples <= 0:
            raise ValueError("chunk-ms is too small")
        self._chunker = _Chunker(chunk_samples)
        self._last_timestamp: int | None = None
        self._last_samples = 0

    def push(self, packet: RtpPacket) -> list[PreparedChunk]:
        chunks: list[PreparedChunk] = []
        for ordered in self._jitter.push(packet):
            chunks.extend(
                self._chunk_from(pts_ms, pcm, False) for pts_ms, pcm in self._consume(ordered)
            )
        return chunks

    def close(self) -> list[PreparedChunk]:
        chunks: list[PreparedChunk] = []
        for packet in self._jitter.flush():
            chunks.extend(self._chunk_from(pts, pcm, False) for pts, pcm in self._consume(packet))
        tail = self._resampler.flush()
        for pts, pcm in self._chunker.push(tail):
            chunks.append(self._chunk_from(pts, pcm, False))
        last = self._chunker.flush()
        if last is not None:
            chunks.append(self._chunk_from(last[0], last[1], True))
        elif chunks:
            closed = chunks[-1]
            chunks[-1] = PreparedChunk(
                stream_id=closed.stream_id,
                source=closed.source,
                ssrc=closed.ssrc,
                payload_type=closed.payload_type,
                codec=closed.codec,
                pts_ms=closed.pts_ms,
                duration_ms=closed.duration_ms,
                final=True,
                pcm=closed.pcm,
            )
        else:
            chunks.append(self._chunk_from(self._chunker.emitted * 1000 // API_SAMPLE_RATE, b"", True))
        return chunks

    def _consume(self, packet: RtpPacket) -> list[tuple[int, bytes]]:
        pcm = decode_payload(self.codec, packet.payload)
        leading = np.zeros(0, dtype=np.int16)
        if self._last_timestamp is not None:
            delta = (packet.timestamp - self._last_timestamp) & 0xFFFFFFFF
            missing = int(delta) - self._last_samples
            if 0 < missing < self.codec.clock_rate:
                leading = np.zeros(missing, dtype=np.int16)
        self._last_timestamp = packet.timestamp
        self._last_samples = int(pcm.size)
        converted = self._resampler.push(np.concatenate((leading, pcm)))
        return self._chunker.push(converted)

    def _chunk_from(self, pts_ms: int, pcm: bytes, final: bool) -> PreparedChunk:
        duration_ms = 0 if not pcm else int(round(len(pcm) / 2 * 1000 / API_SAMPLE_RATE))
        return PreparedChunk(
            stream_id=self.stream_id,
            source=self.source,
            ssrc=self.ssrc,
            payload_type=self.payload_type,
            codec=self.codec.name,
            pts_ms=pts_ms,
            duration_ms=duration_ms,
            final=final,
            pcm=pcm,
        )
