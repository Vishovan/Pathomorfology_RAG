"""Переносимый снимок одной текстовой коллекции для локального Qdrant."""
import base64
import gzip
import json
import struct
from pathlib import Path

from .config import SETTINGS


def write_snapshot(path: Path, *, points, size: int, count: int) -> None:
    header = {
        "format": 1, "collection": SETTINGS.collection, "backend": SETTINGS.embed_backend,
        "model": SETTINGS.embed_model, "size": size, "count": count,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    vector_format = struct.Struct(f"<{size}f")
    written = 0
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as output:
            output.write(json.dumps(header) + "\n")
            for point in points:
                row = {"id": point.id, "payload": point.payload,
                       "vector": base64.b64encode(vector_format.pack(*point.vector)).decode("ascii")}
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                written += 1
        if written != count:
            raise ValueError(f"Снимок неполный: {written}/{count}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_snapshot(path: Path):
    from qdrant_client import QdrantClient, models

    with gzip.open(path, "rt", encoding="utf-8") as source:
        header = json.loads(next(source))
        expected = (SETTINGS.collection, SETTINGS.embed_backend, SETTINGS.embed_model)
        actual = (header["collection"], header["backend"], header["model"])
        if header["format"] != 1 or actual != expected:
            raise ValueError(f"Снимок использует настройки {actual}, текущие настройки {expected}")
        size = header["size"]
        vector_format = struct.Struct(f"<{size}f")
        client = QdrantClient(":memory:")
        client.create_collection(SETTINGS.collection, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
        batch = []
        for row in map(json.loads, source):
            values = vector_format.unpack(base64.b64decode(row["vector"], validate=True))
            batch.append(models.PointStruct(id=row["id"], vector=list(values), payload=row["payload"]))
            if len(batch) == 128:
                client.upsert(SETTINGS.collection, batch)
                batch.clear()
        if batch:
            client.upsert(SETTINGS.collection, batch)
        if client.count(SETTINGS.collection, exact=True).count != header["count"]:
            raise ValueError("Снимок содержит неполную коллекцию или повторяющиеся ID")
    return client
