#!/usr/bin/env python3
# chunk_documents.py

import pickle
from langchain_text_splitters import RecursiveCharacterTextSplitter  # <-- новый импорт

def chunk_documents(documents, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", ",", " ", ""]
    )
    chunks = []
    for doc in documents:
        texts = splitter.split_text(doc["text"])
        for i, text in enumerate(texts):
            chunks.append({
                "text": text,
                "source": doc["source"],
                "chunk_id": i
            })
    return chunks

if __name__ == "__main__":
    with open("documents.pkl", "rb") as f:
        docs = pickle.load(f)
    print(f"Загружено {len(docs)} документов. Разбиваем на чанки...")
    chunks = chunk_documents(docs)
    print(f"Создано {len(chunks)} чанков.")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print("Чанки сохранены в chunks.pkl")