"""RTP header parsing and a small reorder buffer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RtpPacket:
    payload_type: int
    sequence: int
    timestamp: int
    ssrc: int
    marker: bool
    payload: bytes


def parse_rtp(datagram: bytes) -> RtpPacket | None:
    """Return one RTP packet, or None for RTCP and truncated datagrams."""
    if len(datagram) < 12:
        return None
    first = datagram[0]
    if first >> 6 != 2:
        return None
    second = datagram[1]
    # RFC 5761: RTCP packet types 200–204 share a port with RTP.
    if 200 <= second <= 204:
        return None

    padding = (first >> 5) & 0x01
    extension = (first >> 4) & 0x01
    csrc_count = first & 0x0F
    offset = 12 + 4 * csrc_count
    if len(datagram) < offset:
        return None
    if extension:
        if len(datagram) < offset + 4:
            return None
        extension_words = int.from_bytes(datagram[offset + 2 : offset + 4], "big")
        offset += 4 + extension_words * 4
        if len(datagram) < offset:
            return None

    payload = datagram[offset:]
    if padding:
        if not payload:
            return None
        pad = payload[-1]
        if pad == 0 or pad > len(payload):
            return None
        payload = payload[:-pad]

    return RtpPacket(
        payload_type=second & 0x7F,
        sequence=int.from_bytes(datagram[2:4], "big"),
        timestamp=int.from_bytes(datagram[4:8], "big"),
        ssrc=int.from_bytes(datagram[8:12], "big"),
        marker=bool(second & 0x80),
        payload=payload,
    )


def seq_ahead(expected: int, actual: int) -> int:
    """Signed distance actual − expected, wrapping at 16 bits."""
    return ((actual - expected + 32768) & 0xFFFF) - 32768


class JitterBuffer:
    """Hold a few packets so a late one can still land in order."""

    def __init__(self, depth: int = 3) -> None:
        self.depth = max(1, depth)
        self._packets: dict[int, RtpPacket] = {}
        self._next: int | None = None
        self._primed = False

    def push(self, packet: RtpPacket) -> list[RtpPacket]:
        if self._next is None:
            self._next = packet.sequence
        elif seq_ahead(self._next, packet.sequence) < 0:
            return []
        self._packets[packet.sequence] = packet
        return self._drain(force=False)

    def flush(self) -> list[RtpPacket]:
        return self._drain(force=True)

    def _drain(self, force: bool) -> list[RtpPacket]:
        if self._next is None:
            return []
        if not self._primed:
            if len(self._packets) >= self.depth or (force and self._packets):
                self._primed = True
            else:
                return []

        ready: list[RtpPacket] = []
        while True:
            packet = self._packets.pop(self._next, None)
            if packet is not None:
                ready.append(packet)
                self._next = (self._next + 1) & 0xFFFF
                continue
            if not self._packets:
                break
            ahead_seq = min(self._packets, key=lambda seq: seq_ahead(self._next, seq))
            ahead = seq_ahead(self._next, ahead_seq)
            if ahead < 0:
                self._packets.pop(ahead_seq, None)
                continue
            if force or len(self._packets) >= self.depth:
                self._next = (self._next + 1) & 0xFFFF
                continue
            break
        return ready
