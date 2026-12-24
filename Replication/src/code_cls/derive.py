import hashlib

def derive(*tags) -> int:
    payload = "2026:" + ":".join(map(str, tags))
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")
