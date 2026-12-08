"""Listen for RTP and prepare chunks for the GigaAM API.

The API is not called unless --api-url is set. Each POST body is JSON:

    stream_id, source, ssrc, payload_type, codec,
    sample_rate=16000, channels=1, encoding=pcm_s16le,
    pts_ms, duration_ms, final, audio_b64

audio_b64 is mono pcm_s16le. The same JSON is appended to out/<stream>.jsonl.
A WAV of the same audio is written next to it so the stream can be checked by ear.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from rtp_prep.audio import parse_codec_map
from rtp_prep.server import RtpPrepServer
from rtp_prep.sink import ApiSink, Fanout, FileSink


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Принять RTP и подготовить PCM 16 кГц для API GigaAM."
    )
    parser.add_argument("--bind", default="0.0.0.0", help="адрес UDP-сокета")
    parser.add_argument("--port", type=int, default=40000, help="порт RTP")
    parser.add_argument("--chunk-ms", type=int, default=200, help="длина куска для API")
    parser.add_argument(
        "--idle-sec",
        type=float,
        default=2.0,
        help="тишина, после которой поток закрывается и уходит final",
    )
    parser.add_argument(
        "--jitter",
        type=int,
        default=3,
        help="сколько пакетов подержать, чтобы собрать их по sequence",
    )
    parser.add_argument("--out", default="out", help="каталог WAV и JSONL")
    parser.add_argument(
        "--api-url",
        default="",
        help="куда POST-ить готовый JSON, когда API уже поднят",
    )
    parser.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="PT=CODEC/RATE[/CHANNELS]",
        help="динамический payload type, например 96=l16/16000/1. "
        "По умолчанию 0=pcmu/8000, 8=pcma/8000, 10=l16/44100/2, 11=l16/44100/1",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.chunk_ms <= 0:
        raise SystemExit("--chunk-ms должен быть больше 0")
    if args.idle_sec <= 0:
        raise SystemExit("--idle-sec должен быть больше 0")

    try:
        codecs = parse_codec_map(args.map)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    sinks: list[object] = [FileSink(Path(args.out))]
    if args.api_url:
        logging.getLogger("rtp_prep").info("отправка чанков на %s", args.api_url)
        sinks.append(ApiSink(args.api_url))
    else:
        logging.getLogger("rtp_prep").info(
            "API не задан: чанки пишутся в %s. Позже укажите --api-url",
            args.out,
        )

    server = RtpPrepServer(
        bind=args.bind,
        port=args.port,
        codecs=codecs,
        chunk_ms=args.chunk_ms,
        idle_sec=args.idle_sec,
        jitter_packets=args.jitter,
        sink=Fanout(sinks),
    )
    try:
        server.serve()
    except KeyboardInterrupt:
        logging.getLogger("rtp_prep").info("остановка")
    finally:
        for sink in sinks:
            sink.close()


if __name__ == "__main__":
    main()
