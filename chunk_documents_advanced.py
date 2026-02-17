#!/usr/bin/env python3
# chunk_documents_advanced.py — мультистратегическое чанкование

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import nltk
import re

# Загружаем данные для NLTK (для разделения на предложения)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def semantic_chunking_by_sentences(text, model_name='all-MiniLM-L6-v2', threshold=0.6):
    """
    Семантическое чанкование по предложениям.
    Разбивает на предложения, затем группирует семантически близкие.
    Источник: [citation:2]
    """
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    
    if len(sentences) <= 1:
        return [text]
    
    model = SentenceTransformer(model_name)
    embeddings = model.encode(sentences)
    
    chunks = []
    current_chunk = [sentences[0]]
    current_emb = embeddings[0]
    
    for i in range(1, len(sentences)):
        # Косинусное сходство
        similarity = np.dot(embeddings[i], embeddings[i-1]) / (
            np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i-1])
        )
        
        if similarity < threshold:
            # Начинаем новый чанк
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i]]
            current_emb = embeddings[i]
        else:
            current_chunk.append(sentences[i])
    
    chunks.append(" ".join(current_chunk))
    return chunks

def sentence_window_chunking(text, window_size=2):
    """
    Sentence Window Retrieval подготовка.
    Создаёт чанки-предложения с метаданными о соседях.
    Источник: [citation:6]
    """
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    
    chunks_with_context = []
    for i, sent in enumerate(sentences):
        # Определяем окно контекста
        start = max(0, i - window_size)
        end = min(len(sentences), i + window_size + 1)
        context = " ".join(sentences[start:end])
        
        chunks_with_context.append({
            "text": sent,
            "context": context,
            "position": i,
            "total_sentences": len(sentences)
        })
    
    return chunks_with_context

def fixed_size_chunking(text, chunk_size=800, overlap=150):
    """
    Классическое чанкование фиксированного размера с перекрытием.
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    
    return chunks

def create_multi_granularity_chunks(documents):
    """
    Создаёт чанки разной гранулярности из всех документов.
    """
    all_chunks = []
    
    for doc_idx, doc in enumerate(documents):
        text = doc["text"]
        source = doc["source"]
        
        # 1. Очень мелкие чанки (предложения) для точного поиска
        sentences = nltk.sent_tokenize(text)
        for sent_idx, sent in enumerate(sentences):
            if len(sent) > 30:  # игнорируем слишком короткие
                all_chunks.append({
                    "text": sent,
                    "source": source,
                    "chunk_id": f"{doc_idx}_sent_{sent_idx}",
                    "granularity": "sentence",
                    "doc_index": doc_idx
                })
        
        # 2. Средние чанки (семантические группы)
        semantic_chunks = semantic_chunking_by_sentences(text)
        for sem_idx, chunk in enumerate(semantic_chunks):
            all_chunks.append({
                "text": chunk,
                "source": source,
                "chunk_id": f"{doc_idx}_sem_{sem_idx}",
                "granularity": "semantic",
                "doc_index": doc_idx
            })
        
        # 3. Крупные чанки для общего контекста
        large_chunks = fixed_size_chunking(text, chunk_size=1500, overlap=300)
        for large_idx, chunk in enumerate(large_chunks):
            all_chunks.append({
                "text": chunk,
                "source": source,
                "chunk_id": f"{doc_idx}_large_{large_idx}",
                "granularity": "large",
                "doc_index": doc_idx
            })
        
        # 4. Sentence window chunks (специальные)
        window_chunks = sentence_window_chunking(text)
        for win_idx, chunk_data in enumerate(window_chunks):
            all_chunks.append({
                "text": chunk_data["text"],
                "context": chunk_data["context"],
                "source": source,
                "chunk_id": f"{doc_idx}_win_{win_idx}",
                "granularity": "window",
                "position": chunk_data["position"],
                "doc_index": doc_idx
            })
    
    return all_chunks

if __name__ == "__main__":
    with open("documents.pkl", "rb") as f:
        docs = pickle.load(f)
    
    print(f"Загружено {len(docs)} документов. Создаём мультигранулярные чанки...")
    chunks = create_multi_granularity_chunks(docs)
    print(f"Создано {len(chunks)} чанков разной гранулярности.")
    
    with open("chunks_advanced.pkl", "wb") as f:
        pickle.dump(chunks, f)
    
    print("Чанки сохранены в chunks_advanced.pkl")