from __future__ import annotations

import socket
import struct
from app.config import CLAMAV_HOST, CLAMAV_PORT, MALWARE_SCAN_REQUIRED


def scan_bytes(content: bytes, timeout: float = 20.0) -> None:
    """Send bytes to a private clamd INSTREAM socket. Fail closed when scanning is required."""
    if not MALWARE_SCAN_REQUIRED:
        return
    if not content:
        raise ValueError("Empty upload")
    try:
        with socket.create_connection((CLAMAV_HOST, CLAMAV_PORT), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(b"zINSTREAM\0")
            for offset in range(0, len(content), 1024 * 1024):
                chunk = content[offset:offset + 1024 * 1024]
                sock.sendall(struct.pack("!I", len(chunk)))
                sock.sendall(chunk)
            sock.sendall(struct.pack("!I", 0))
            response = sock.recv(4096).decode("utf-8", errors="replace").strip()
    except OSError as exc:
        raise RuntimeError("Malware scanner is unavailable") from exc
    if response.endswith("FOUND"):
        raise ValueError("Malware detected in uploaded file")
    if not response.endswith("OK"):
        raise RuntimeError("Malware scanner returned an invalid response")
