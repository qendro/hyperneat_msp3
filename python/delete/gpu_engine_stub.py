#!/usr/bin/env python3
import json
import struct
import sys
from pathlib import Path


def read_exact(count: int) -> bytes:
    data = b""
    while len(data) < count:
        chunk = sys.stdin.buffer.read(count - len(data))
        if not chunk:
            return b""
        data += chunk
    return data


def main() -> None:
    header = read_exact(4)
    if len(header) != 4:
        return
    length = struct.unpack(">I", header)[0]
    _payload = read_exact(length)
    if len(_payload) != length:
        return
    try:
        term = _payload
        log_entry = {
            "bytes": length,
            "raw_binary": list(term),
        }
        log_path = Path(__file__).resolve().parent.parent / "data" / "logs" / "gpu_stub.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_file:
            json.dump(log_entry, log_file)
            log_file.write("\n")
    except Exception:
        pass
    response = b"EVAL 0 0 0 true\n"
    sys.stdout.buffer.write(response)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()

