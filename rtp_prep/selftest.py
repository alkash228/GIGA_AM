"""Checks the RTP parser, G.711 decode, and the prepared API chunk."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from rtp_prep.audio import Codec, PreparedChunk, StreamAssembler, decode_payload, parse_codec_map
from rtp_prep.g711 import decode_alaw, decode_ulaw, encode_ulaw
from rtp_prep.resample import StreamResampler
from rtp_prep.rtp import parse_rtp
from rtp_prep.server import RtpPrepServer
from rtp_prep.sink import ApiSink, FileSink


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def test_codec_vectors() -> None:
    check(int(decode_ulaw(bytes([0xFF]))[0]) == 0, "ulaw 0xFF must be silence")
    check(int(decode_ulaw(bytes([0x00]))[0]) == -32124, "ulaw 0x00 vector mismatch")
    check(int(decode_alaw(bytes([0xD5]))[0]) == 8, "alaw 0xD5 vector mismatch")
    check(int(decode_alaw(bytes([0x55]))[0]) == -8, "alaw 0x55 vector mismatch")
    check(parse_rtp(bytes([0x80, 200, 0, 0])) is None, "RTCP must be ignored")

    extension = bytes([0x90, 0, 0, 1, 0, 0, 0, 160, 0, 0, 0, 1, 0, 0, 0, 0]) + bytes([0xFF, 0xFF])
    packet = parse_rtp(extension)
    check(packet is not None and packet.payload == bytes([0xFF, 0xFF]), "RTP extension was not stripped")

    padded = bytes([0xA0, 0, 0, 1, 0, 0, 0, 160, 0, 0, 0, 1, 0xFF, 0, 0, 3])
    packet = parse_rtp(padded)
    check(packet is not None and packet.payload == bytes([0xFF]), "RTP padding was not stripped")

    stereo = np.array([1000, 3000, -1000, -3000], dtype=">i2").tobytes()
    mono = decode_payload(Codec("l16", 16000, 2), stereo)
    check(mono.tolist() == [2000, -2000], f"l16 stereo downmix {mono.tolist()}")


def test_ulaw_roundtrip() -> None:
    time_axis = np.arange(8000) / 8000
    original = (np.sin(2 * np.pi * 440 * time_axis) * 12000).astype(np.int16)
    decoded = decode_ulaw(encode_ulaw(original)).astype(np.float64)
    correlation = np.corrcoef(original.astype(np.float64), decoded)[0, 1]
    check(correlation > 0.95, f"ulaw roundtrip correlation {correlation:.3f}")


def test_resampler() -> None:
    source = np.full(8000, 1000, dtype=np.int16)
    resampler = StreamResampler(8000, 16000)
    output = resampler.push(source)
    output = np.concatenate((output, resampler.flush()))
    check(15900 <= output.size <= 16100, f"resampler length {output.size}")
    check(abs(float(output.mean()) - 1000) < 5, f"resampler mean {output.mean()}")


def test_loss_becomes_silence() -> None:
    codec = parse_codec_map([])[0]
    assembler = StreamAssembler("s", "127.0.0.1:1", 1, 0, codec, 20, jitter_packets=1)
    tone = np.full(160, 2000, dtype=np.int16)
    payload = encode_ulaw(tone)

    def packet(seq: int, timestamp: int) -> bytes:
        header = bytes([0x80, 0]) + seq.to_bytes(2, "big") + timestamp.to_bytes(4, "big")
        header += (1).to_bytes(4, "big")
        return header + payload

    first = parse_rtp(packet(0, 0))
    third = parse_rtp(packet(2, 320))
    check(first is not None and third is not None, "test packets did not parse")
    assembler.push(first)
    chunks = assembler.push(third)
    chunks.extend(assembler.close())
    pcm = b"".join(chunk.pcm for chunk in chunks)
    samples = np.frombuffer(pcm, dtype="<i2")
    # 160 + 160 lost + 160 = 480 source samples, about 960 after 8 → 16 kHz.
    check(900 <= samples.size <= 1020, f"loss concealment length {samples.size}")
    # 8 kHz gap is 160 samples; after 2x resample it sits past the first ~320 samples.
    quiet = samples[400:520]
    check(quiet.size == 120 and np.max(np.abs(quiet)) < 50, "lost packet was not replaced with silence")


def test_udp_and_files() -> None:
    with tempfile.TemporaryDirectory() as directory:
        sink = FileSink(Path(directory))
        server = RtpPrepServer(
            bind="127.0.0.1",
            port=0,
            codecs=parse_codec_map([]),
            chunk_ms=200,
            idle_sec=0.4,
            jitter_packets=3,
            sink=sink,
        )
        thread = threading.Thread(target=server.serve, daemon=True)
        thread.start()
        check(server.ready.wait(2), "server did not bind")

        time_axis = np.arange(8000) / 8000
        pcm = (np.sin(2 * np.pi * 440 * time_axis) * 12000).astype(np.int16)
        law = encode_ulaw(pcm)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for index in range(0, len(law), 160):
                payload = law[index : index + 160]
                seq = index // 160
                timestamp = seq * 160
                header = bytes([0x80, 0]) + seq.to_bytes(2, "big")
                header += timestamp.to_bytes(4, "big") + (0x1234).to_bytes(4, "big")
                sock.sendto(header + payload, ("127.0.0.1", server.port))
        finally:
            sock.close()

        time.sleep(1.0)
        server.stop()
        thread.join(2)
        sink.close()

        wavs = list(Path(directory).glob("*.wav"))
        check(len(wavs) == 1, f"expected one wav, got {wavs}")
        with wave.open(str(wavs[0]), "rb") as handle:
            check(handle.getframerate() == 16000, "wav rate")
            check(handle.getnchannels() == 1, "wav channels")
            frames = handle.getnframes()
        seconds = frames / 16000
        check(0.97 <= seconds <= 1.03, f"wav duration {seconds:.3f}s")

        lines = wavs[0].with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
        bodies = [json.loads(line) for line in lines if line]
        check(bodies, "jsonl is empty")
        check(bodies[-1]["final"] is True, "last chunk is not final")
        check(bodies[0]["sample_rate"] == 16000, "api sample rate")
        check(bodies[0]["encoding"] == "pcm_s16le", "api encoding")
        check(bodies[0]["channels"] == 1, "api channels")
        audio = b"".join(__import__("base64").b64decode(body["audio_b64"]) for body in bodies)
        check(len(audio) == frames * 2, "jsonl audio and wav diverged")


def test_api_post() -> None:
    received: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length)))
            self.send_response(204)
            self.end_headers()

        def log_message(self, fmt: str, *args: object) -> None:
            return None

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        sink = ApiSink(f"http://127.0.0.1:{httpd.server_address[1]}/v1/audio")
        chunk = PreparedChunk(
            stream_id="1.2.3.4:5000:00000001",
            source="1.2.3.4:5000",
            ssrc=1,
            payload_type=0,
            codec="pcmu",
            pts_ms=0,
            duration_ms=20,
            final=False,
            pcm=(np.zeros(320, dtype="<i2")).tobytes(),
        )
        sink.write(chunk)
        deadline = time.monotonic() + 2
        while not received and time.monotonic() < deadline:
            time.sleep(0.02)
        sink.close()
    finally:
        httpd.shutdown()

    check(len(received) == 1, "API did not receive the chunk")
    check(received[0]["codec"] == "pcmu", "API codec field")
    check(received[0]["sample_rate"] == 16000, "API rate field")
    check(isinstance(received[0]["audio_b64"], str) and received[0]["audio_b64"], "API audio")


def main() -> None:
    test_codec_vectors()
    test_ulaw_roundtrip()
    test_resampler()
    test_loss_becomes_silence()
    test_udp_and_files()
    test_api_post()
    print("ok")


if __name__ == "__main__":
    main()
