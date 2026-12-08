"""RTP → PCM 16 кГц для будущего API GigaAM.

Запуск из этого каталога:

    .venv\\Scripts\\python prepare_rtp.py --port 40000
"""

from rtp_prep.__main__ import main

if __name__ == "__main__":
    main()
