"""UDP listener: RTP in, prepared 16 kHz chunks out."""

from __future__ import annotations

import logging
import socket
import threading
import time

from rtp_prep.audio import Codec, StreamAssembler
from rtp_prep.rtp import parse_rtp

log = logging.getLogger("rtp_prep")


class RtpPrepServer:
    def __init__(
        self,
        bind: str,
        port: int,
        codecs: dict[int, Codec],
        chunk_ms: int,
        idle_sec: float,
        jitter_packets: int,
        sink: object,
    ) -> None:
        self.bind = bind
        self.port = port
        self.codecs = codecs
        self.chunk_ms = chunk_ms
        self.idle_sec = idle_sec
        self.jitter_packets = jitter_packets
        self.sink = sink
        self.ready = threading.Event()
        self._stop = threading.Event()
        self._streams: dict[tuple[str, int, int], tuple[StreamAssembler, float]] = {}
        self._unknown: set[tuple[str, int, int]] = set()
        self._sock: socket.socket | None = None

    def serve(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.bind, self.port))
        except OSError as exc:
            sock.close()
            raise SystemExit(f"не удалось занять {self.bind}:{self.port}: {exc}") from exc
        self.port = sock.getsockname()[1]
        self._sock = sock
        sock.settimeout(0.05)
        self.ready.set()
        log.info(
            "слушаю RTP на %s:%s; на выход PCM %s Гц, моно, куски %s мс",
            self.bind,
            self.port,
            16000,
            self.chunk_ms,
        )
        try:
            while not self._stop.is_set():
                try:
                    data, addr = sock.recvfrom(4096)
                except TimeoutError:
                    self._retire(time.monotonic())
                    continue
                now = time.monotonic()
                self._on_datagram(data, addr, now)
                self._retire(now)
        finally:
            self._retire(time.monotonic(), force=True)
            sock.close()
            self._sock = None

    def stop(self) -> None:
        self._stop.set()

    def _on_datagram(self, data: bytes, addr: tuple[str, int], now: float) -> None:
        packet = parse_rtp(data)
        if packet is None or not packet.payload:
            return
        codec = self.codecs.get(packet.payload_type)
        if codec is None:
            marker = (addr[0], addr[1], packet.payload_type)
            if marker not in self._unknown:
                self._unknown.add(marker)
                log.warning(
                    "payload type %s от %s:%s не описан, пакеты пропускаются. "
                    "Разбираются pcmu, pcma и l16; динамический тип задаётся так: "
                    "--map %s=pcmu/8000",
                    packet.payload_type,
                    addr[0],
                    addr[1],
                    packet.payload_type,
                )
            return

        key = (addr[0], addr[1], packet.ssrc)
        state = self._streams.get(key)
        if state is None:
            stream_id = f"{addr[0]}:{addr[1]}:{packet.ssrc:08x}"
            assembler = StreamAssembler(
                stream_id=stream_id,
                source=f"{addr[0]}:{addr[1]}",
                ssrc=packet.ssrc,
                payload_type=packet.payload_type,
                codec=codec,
                chunk_ms=self.chunk_ms,
                jitter_packets=self.jitter_packets,
            )
            log.info(
                "поток %s, кодек %s, pt=%s, %s Гц",
                stream_id,
                codec.name,
                packet.payload_type,
                codec.clock_rate,
            )
        else:
            assembler = state[0]
            if packet.payload_type != assembler.payload_type:
                return
        self._streams[key] = (assembler, now)
        self._publish(assembler.push(packet))

    def _publish(self, chunks: list) -> None:
        for chunk in chunks:
            if chunk.pcm:
                log.info(
                    "%s pts=%s мс, %s мс, %s байт%s",
                    chunk.stream_id,
                    chunk.pts_ms,
                    chunk.duration_ms,
                    len(chunk.pcm),
                    ", final" if chunk.final else "",
                )
            self.sink.write(chunk)

    def _retire(self, now: float, force: bool = False) -> None:
        for key, (assembler, seen) in list(self._streams.items()):
            if force or now - seen >= self.idle_sec:
                self._publish(assembler.close())
                self.sink.close_stream(assembler.stream_id)
                log.info("поток %s закрыт", assembler.stream_id)
                del self._streams[key]
