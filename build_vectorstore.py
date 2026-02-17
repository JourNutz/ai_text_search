#!/usr/bin/env python3
# build_vectorstore.py — создаёт эмбеддинги и FAISS индекс

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def main():
    # Загружаем чанки
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    texts = [chunk["text"] for chunk in chunks]
    metadata = [{"source": chunk["source"], "chunk_id": chunk["chunk_id"]} for chunk in chunks]

    print(f"Загружено {len(texts)} чанков. Создаём эмбеддинги...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts, show_progress_bar=True).astype('float32')

    # Строим FAISS индекс (внутреннее произведение — косинусная близость)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Сохраняем индекс
    faiss.write_index(index, "faiss_index.bin")
    print("Индекс сохранён в faiss_index.bin")

    # Сохраняем метаданные вместе с текстами для удобного доступа при поиске
    with open("metadata.pkl", "wb") as f:
        pickle.dump({"texts": texts, "metadata": metadata}, f)
    print("Метаданные сохранены в metadata.pkl")

if __name__ == "__main__":
    main()