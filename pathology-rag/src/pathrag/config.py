import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"


def _ollama_embeddings() -> bool:
    return os.getenv("PATHRAG_EMBED_BACKEND") == "ollama"


def _env(name: str, default: str | None = None):
    """Фабрика значения из окружения: читается при создании Settings, а не при импорте модуля."""
    return field(default_factory=lambda: os.getenv(name) or default)


@dataclass(frozen=True)
class Settings:
    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str | None = _env("QDRANT_API_KEY")
    qdrant_path: str | None = _env("QDRANT_PATH")  # локальный режим без Docker
    qdrant_snapshot: str | None = _env("PATHRAG_QDRANT_SNAPSHOT")
    embed_backend: str = _env("PATHRAG_EMBED_BACKEND", "huggingface")
    embed_ollama_url: str = _env("PATHRAG_EMBED_OLLAMA_URL", "http://127.0.0.1:11434")
    embed_ollama_context: int = field(default_factory=lambda: int(os.getenv("PATHRAG_EMBED_OLLAMA_NUM_CTX") or "8192"))
    embed_ollama_token_batch: int = field(
        default_factory=lambda: int(os.getenv("PATHRAG_EMBED_OLLAMA_NUM_BATCH") or "4096")
    )
    collection: str = field(default_factory=lambda: os.getenv("PATHRAG_COLLECTION") or (
        "pathology_text_ollama" if _ollama_embeddings() else "pathology_text"
    ))
    embed_model: str = field(default_factory=lambda: os.getenv("PATHRAG_EMBED_MODEL") or (
        "bge-m3:latest" if _ollama_embeddings() else "BAAI/bge-m3"
    ))
    device: str = _env("PATHRAG_DEVICE", "cpu")
    embed_batch_size: int = field(default_factory=lambda: int(os.getenv("PATHRAG_EMBED_BATCH", "16")))
    embed_max_tokens: int = 1024

    # чанкинг (в символах)
    chunk_max_chars: int = 1800
    chunk_overlap_chars: int = 200
    chunk_min_chars: int = 200
    split_level: int = 3  # заголовки глубже склеиваются в текст

    ocr_langs: tuple = ("ru", "en")

    # изображения (этап 3)
    images_collection: str = field(default_factory=lambda: os.getenv("PATHRAG_IMAGES_COLLECTION") or (
        "pathology_images_ollama" if _ollama_embeddings() else "pathology_images"
    ))
    # "vinid/plip" включает векторный поиск по самим изображениям; пусто = только по подписям
    image_model: str = _env("PATHRAG_IMAGE_MODEL", "")
    images_dir: Path = ROOT / "data" / "images"
    thumb_max_px: int = 768
    min_image_px: int = 120

    sources_file: Path = ROOT / "sources.yaml"
    crawl_file: Path = ROOT / "configs" / "crawl.yaml"
    processed_dir: Path = ROOT / "data" / "processed"
    knowledge_dir: Path = KNOWLEDGE_DIR


SETTINGS = Settings()
