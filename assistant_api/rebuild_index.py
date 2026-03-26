"""
Пересборка векторного индекса и очистка кеша ответов после смены data/docs.txt.

Запуск из корня проекта (рядом с requirements.txt):
    python3 assistant_api/rebuild_index.py

Или из папки assistant_api:
    python3 rebuild_index.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    load_dotenv(_env)
else:
    load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    print("Ошибка: задайте OPENAI_API_KEY в .env или в окружении.")
    sys.exit(1)

from vector_store import VectorStore, ASSISTANT_API_DIR
from cache import RAGCache


def main() -> None:
    docs = ASSISTANT_API_DIR / "data" / "docs.txt"
    if not docs.is_file():
        print(f"Файл не найден: {docs}")
        sys.exit(1)

    cache_path = str(ASSISTANT_API_DIR / "api_rag_cache.db")
    print("Пересборка индекса (эмбеддинги OpenAI)...")
    store = VectorStore(collection_name="api_rag_collection")
    store.rebuild_from_file(str(docs))
    RAGCache(db_path=cache_path).clear()
    print("Готово: индекс обновлён, кеш ответов очищен.")


if __name__ == "__main__":
    main()
