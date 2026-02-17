#!/usr/bin/env python3
# rag_query.py — максимальная точность с cross-encoder реранжировкой

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from llama_cpp import Llama

# ---------- НАСТРОЙКИ ----------
LLM_MODEL_PATH = "models/Phi-3-mini-4k-instruct-q4.gguf"
N_GPU_LAYERS = 35               # все слои на GPU (если памяти хватает)
N_CTX = 4096                     # контекст модели (не менять)
TOP_K_FAISS = 10                 # сколько чанков получаем от FAISS (для реранжировки)
TOP_K_RERANKED = 5                # сколько лучших отдаём LLM
TEMPERATURE = 0.2                 # строгое следование контексту
TOP_P = 0.9
MAX_TOKENS = 800
CROSS_ENCODER_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'  # лёгкий и быстрый
# --------------------------------

def load_resources():
    print("Загрузка эмбеддера...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    print("Загрузка FAISS индекса...")
    index = faiss.read_index("faiss_index.bin")

    print("Загрузка метаданных...")
    with open("metadata.pkl", "rb") as f:
        data = pickle.load(f)
    texts = data["texts"]
    metadata = data["metadata"]

    print("Загрузка cross-encoder для реранжировки...")
    reranker = CrossEncoder(CROSS_ENCODER_MODEL)

    print("Загрузка LLM... (это может занять минуту)")
    llm = Llama(
        model_path=LLM_MODEL_PATH,
        n_ctx=N_CTX,
        n_gpu_layers=N_GPU_LAYERS,
        n_threads=8,
        n_batch=512,
        offload_kqv=True,
        verbose=False
    )
    return embedder, index, texts, metadata, reranker, llm

def search(query, embedder, index, texts, metadata, k=TOP_K_FAISS):
    """Получаем k чанков от FAISS (грубый поиск)."""
    query_emb = embedder.encode([query]).astype('float32')
    scores, indices = index.search(query_emb, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        results.append({
            "text": texts[idx],
            "source": metadata[idx]["source"],
            "chunk_id": metadata[idx]["chunk_id"],
            "score": scores[0][i]      # оригинальный score от FAISS
        })
    return results

def rerank(query, chunks, reranker, top_k=TOP_K_RERANKED):
    """Переранжирует чанки с помощью cross-encoder и возвращает top_k."""
    if not chunks:
        return chunks
    pairs = [[query, chunk["text"]] for chunk in chunks]
    rerank_scores = reranker.predict(pairs)
    for chunk, score in zip(chunks, rerank_scores):
        chunk["rerank_score"] = float(score)
    # сортируем по убыванию нового score
    sorted_chunks = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return sorted_chunks[:top_k]

def make_prompt(query, retrieved_chunks):
    context = "\n\n".join([f"[{ch['source']}, фрагмент {ch['chunk_id']}]: {ch['text']}" for ch in retrieved_chunks])
    
    prompt = f"""<|user|>
Ты — эксперт по вымышленной вселенной Кеплер, описанной в предоставленных текстах. 
Твоя задача — отвечать на вопросы, используя ТОЛЬКО информацию из приведённого ниже КОНТЕКСТА.
Ни в коем случае не добавляй никаких фактов, имён или событий, которых нет в контексте.
Если в контексте нет ответа на вопрос, скажи ровно одну фразу: "В предоставленных текстах нет информации об этом."
Если информация есть, дай развёрнутый ответ, обобщая все упоминания из контекста. Постарайся перечислить все детали и составить полный список, если вопрос требует перечисления.

КОНТЕКСТ:
{context}

ВОПРОС: {query}
<|end|>
<|assistant|>"""
    return prompt

def main():
    embedder, index, texts, metadata, reranker, llm = load_resources()
    print("\nСистема готова. Введите ваш вопрос (или 'выход' для завершения).\n")

    while True:
        query = input("\nВопрос: ").strip()
        if query.lower() in ("выход", "exit", "quit"):
            break
        if not query:
            continue

        # 1. Грубый поиск (FAISS)
        faiss_chunks = search(query, embedder, index, texts, metadata)
        if not faiss_chunks:
            print("Ничего не найдено.")
            continue

        # 2. Реранжировка (cross-encoder)
        print(f"Реранжировка {len(faiss_chunks)} чанков...")
        best_chunks = rerank(query, faiss_chunks, reranker)

        # 3. Формируем промпт и генерируем ответ
        prompt = make_prompt(query, best_chunks)
        print("Генерация ответа...")
        output = llm(
            prompt,
            max_tokens=MAX_TOKENS,
            stop=["<|end|>"],
            echo=False,
            temperature=TEMPERATURE,
            top_p=TOP_P
        )
        answer = output["choices"][0]["text"].strip()
        print("\nОтвет:", answer)
        print("\n--- Источники (после реранжировки) ---")
        for r in best_chunks:
            print(f"  - {r['source']} (фрагмент {r['chunk_id']}, FAISS score: {r['score']:.2f}, rerank score: {r.get('rerank_score', 0):.3f})")

if __name__ == "__main__":
    main()