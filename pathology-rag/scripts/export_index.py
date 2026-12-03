#!/usr/bin/env python3
"""Сохраняет векторы и payload текстового Qdrant в переносимый снимок."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qdrant_client.models import Distance, VectorParams

from pathrag.config import SETTINGS
from pathrag.index import get_client
from pathrag.index_snapshot import write_snapshot


def scroll_points(client):
    offset = None
    while True:
        points, offset = client.scroll(SETTINGS.collection, offset=offset, limit=128, with_vectors=True)
        yield from points
        if offset is None:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    client = get_client()
    vectors = client.get_collection(SETTINGS.collection).config.params.vectors
    if not isinstance(vectors, VectorParams) or vectors.distance != Distance.COSINE:
        parser.error("Ожидается коллекция с одним dense-вектором и косинусным расстоянием")
    count = client.count(SETTINGS.collection, exact=True).count
    if not count:
        parser.error("Коллекция пуста")
    write_snapshot(args.output, points=scroll_points(client), size=vectors.size, count=count)
    print(f"Записано {count} точек в {args.output}")


if __name__ == "__main__":
    main()
