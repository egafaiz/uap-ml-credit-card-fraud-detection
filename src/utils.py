"""Fungsi bantu untuk menyimpan metadata model (threshold, waktu training, dll)."""
import json

from config import META_PATH


def update_meta(key: str, value: dict) -> None:
    meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    meta[key] = value
    META_PATH.write_text(json.dumps(meta, indent=2))


def load_meta() -> dict:
    return json.loads(META_PATH.read_text())
