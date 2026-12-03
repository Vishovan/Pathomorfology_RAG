#!/usr/bin/env python3
"""Индексация снимка корпуса BM25 без повторного извлечения и нарезки текста."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pathrag.blocks import Chunk
from pathrag.config import SETTINGS
from pathrag.index import chunks_to_nodes, get_client, get_embed_model, get_vector_store
from pathrag.retrieval.hybrid_retriever import _load_knowledge_corpus


def prepare_snapshot():
    citation_fields = ("section_path", "page_start", "page_end", "doi", "pmid", "url")
    rows = []
    for doc in _load_knowledge_corpus():
        old_fields = citation_fields[:-1] if doc["category"] != "textbook_chunk" else citation_fields
        identity = {key: value for key, value in doc.items() if key not in old_fields}
        rows.append((json.dumps(identity, ensure_ascii=False, sort_keys=True), doc))
    rows.sort(key=lambda pair: pair[0])
    if not rows:
        raise ValueError("Корпус пуст")
    model = f"{SETTINGS.embed_backend}:{SETTINGS.embed_model}"
    signature = hashlib.sha256("\n".join(["snapshot-v1", model, *(row for row, _ in rows)]).encode()).hexdigest()
    chunks = []
    for chunk_index, (_, doc) in enumerate(rows):
        if not doc["text"] or not doc["text"].strip():
            raise ValueError(f"Пустой текст чанка {doc['id']}")
        metadata = {
            "chunk_index": chunk_index,
            "corpus_id": doc["id"],
            "corpus_signature": signature,
            "book_title": doc["source"],
            "section_path": doc["title"],
            "page_reference": doc["page_reference"],
            **{key: doc[key] for key in ("url", "license", "category", "organ", "nosology",
                                        "page_start", "page_end", "doi", "pmid") if doc.get(key)},
        }
        chunks.append(Chunk(text=doc["text"], metadata=metadata))
    return chunks, signature


def existing_ids(client, expected_ids, signature):
    collection = SETTINGS.collection
    ids = set()
    if not client.collection_exists(collection):
        return ids

    offset = None
    while True:
        points, offset = client.scroll(
            collection, offset=offset, limit=256, with_payload=["corpus_signature"], with_vectors=False,
        )
        for point in points:
            if str(point.id) not in expected_ids or (point.payload or {}).get("corpus_signature") != signature:
                raise ValueError(f"Коллекция {collection} содержит другой индекс. Задайте новый PATHRAG_COLLECTION.")
            ids.add(str(point.id))
        if offset is None:
            return ids


def index_snapshot(chunks, signature):
    from llama_index.core import StorageContext, VectorStoreIndex

    nodes = chunks_to_nodes(chunks, f"pathrag-snapshot:{signature}")
    excluded = ["corpus_signature", "corpus_id", "page_reference", "license", "doi", "pmid"]
    for node in nodes:
        node.excluded_embed_metadata_keys = [*node.excluded_embed_metadata_keys, *excluded]
        node.excluded_llm_metadata_keys = [*node.excluded_llm_metadata_keys, "corpus_signature", "corpus_id"]

    expected_ids = {node.node_id for node in nodes}
    client = get_client()
    indexed = existing_ids(client, expected_ids, signature)
    pending = [node for node in nodes if node.node_id not in indexed]
    if pending:
        storage = StorageContext.from_defaults(vector_store=get_vector_store())
        vector_index = VectorStoreIndex(
            [], storage_context=storage, embed_model=get_embed_model(), insert_batch_size=128, show_progress=True,
        )
        vector_index.insert_nodes(pending)
    verified = existing_ids(client, expected_ids, signature)
    if verified != expected_ids:
        raise RuntimeError(f"Индексация неполная: {len(verified)}/{len(expected_ids)}. Повторите команду.")
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="проверить корпус без подключения к сервисам")
    args = parser.parse_args()
    try:
        chunks, signature = prepare_snapshot()
        print(f"Чанков: {len(chunks)}. Коллекция: {SETTINGS.collection}. Модель: {SETTINGS.embed_model}.", flush=True)
        print(f"Снимок: {signature}", flush=True)
        if not args.dry_run:
            inserted = index_snapshot(chunks, signature)
            print(f"Проверено точек: {len(chunks)}. Добавлено: {inserted}.")
    except Exception as exc:
        parser.exit(1, f"Индексация прервана: {exc}\n")


if __name__ == "__main__":
    main()
