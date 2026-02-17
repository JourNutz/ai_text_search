#!/usr/bin/env python3
# build_vectorstore_advanced.py — мультииндексное хранилище

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from collections import defaultdict

def build_indices_by_granularity(chunks):
    """
    Строит отдельные FAISS индексы для каждой гранулярности.
    """
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Группируем чанки по granularity
    chunks_by_gran = defaultdict(list)
    for chunk in chunks:
        gran = chunk.get("granularity", "semantic")
        chunks_by_gran[gran].append(chunk)
    
    indices = {}
    metadata_by_gran = {}
    texts_by_gran = {}
    
    for gran, gran_chunks in chunks_by_gran.items():
        print(f"Обработка {gran} чанков ({len(gran_chunks)} шт.)...")
        
        # Для window chunks используем текст предложения, не контекст
        texts = [ch["text"] for ch in gran_chunks]
        
        # Создаём эмбеддинги
        embeddings = embedder.encode(texts, show_progress_bar=True).astype('float32')
        
        # Строим индекс
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine)
        index.add(embeddings)
        
        indices[gran] = index
        texts_by_gran[gran] = texts
        
        # Сохраняем метаданные
        metadata = []
        for ch in gran_chunks:
            meta = {k: v for k, v in ch.items() if k not in ["text"]}
            metadata.append(meta)
        metadata_by_gran[gran] = metadata
        
        # Сохраняем отдельный файл для каждой гранулярности
        faiss.write_index(index, f"faiss_index_{gran}.bin")
        with open(f"metadata_{gran}.pkl", "wb") as f:
            pickle.dump({"texts": texts, "metadata": metadata}, f)
    
    # Также создаём единый индекс для всех чанков
    print("Создание единого индекса для всех чанков...")
    all_texts = [ch["text"] for ch in chunks]
    all_embeddings = embedder.encode(all_texts, show_progress_bar=True).astype('float32')
    all_index = faiss.IndexFlatIP(all_embeddings.shape[1])
    all_index.add(all_embeddings)
    
    faiss.write_index(all_index, "faiss_index_all.bin")
    with open("metadata_all.pkl", "wb") as f:
        pickle.dump({"texts": all_texts, "metadata": chunks}, f)
    
    return indices, metadata_by_gran, texts_by_gran

if __name__ == "__main__":
    with open("chunks_advanced.pkl", "rb") as f:
        chunks = pickle.load(f)
    
    print(f"Загружено {len(chunks)} чанков. Строим мультииндексы...")
    indices, metadata, texts = build_indices_by_granularity(chunks)
    
    print("Все индексы построены и сохранены.")