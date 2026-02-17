#!/usr/bin/env python3
# load_documents.py — универсальный загрузчик .doc, .docx, .odt, .txt

import os
import sys
import subprocess
import pickle
import shutil
from pathlib import Path

# Библиотеки для каждого формата
try:
    from docx import Document
except ImportError:
    print("Ошибка: установите python-docx: pip install python-docx")
    sys.exit(1)

try:
    from odf import text, teletype
    from odf.opendocument import load
except ImportError:
    print("Ошибка: установите odfpy: pip install odfpy")
    sys.exit(1)

try:
    import chardet
except ImportError:
    print("Ошибка: установите chardet: pip install chardet")
    sys.exit(1)


def extract_docx(filepath):
    doc = Document(filepath)
    full_text = []
    for para in doc.paragraphs:
        if para.text:
            full_text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    if para.text:
                        full_text.append(para.text)
    for section in doc.sections:
        for para in section.header.paragraphs:
            if para.text:
                full_text.append(para.text)
        for para in section.footer.paragraphs:
            if para.text:
                full_text.append(para.text)
    return "\n".join(full_text)


def extract_odt(filepath):
    doc = load(filepath)
    full_text = []
    for p in doc.getElementsByType(text.P):
        full_text.append(teletype.extractText(p))
    for h in doc.getElementsByType(text.H):
        full_text.append(teletype.extractText(h))
    for lst in doc.getElementsByType(text.List):
        for item in lst.getElementsByType(text.ListItem):
            for p in item.getElementsByType(text.P):
                full_text.append(teletype.extractText(p))
    return "\n".join(full_text)


def extract_doc(filepath):
    antiword_path = shutil.which('antiword')
    if antiword_path is None:
        print("antiword не найден в PATH. Установите: brew install antiword")
        return ""
    try:
        result = subprocess.run(
            [antiword_path, filepath],
            capture_output=True,
            text=True,
            timeout=30,
            check=True
        )
        return result.stdout
    except subprocess.TimeoutExpired:
        print(f"Таймаут при обработке {filepath}")
    except subprocess.CalledProcessError as e:
        print(f"Ошибка antiword при обработке {filepath}: {e.stderr}")
    except Exception as e:
        print(f"Неизвестная ошибка: {e}")
    return ""


def extract_txt(filepath):
    with open(filepath, 'rb') as f:
        raw = f.read()
        detected = chardet.detect(raw)
        encoding = detected.get('encoding', 'utf-8')
        try:
            return raw.decode(encoding)
        except:
            return raw.decode('utf-8', errors='ignore')


def load_documents_from_folder(folder_path):
    supported = {'.docx', '.odt', '.doc', '.txt'}
    docs = []
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if not os.path.isfile(filepath):
            continue
        ext = Path(filename).suffix.lower()
        if ext not in supported:
            continue

        print(f"Обработка: {filename}...", end=' ', flush=True)
        text = ""
        try:
            if ext == '.docx':
                text = extract_docx(filepath)
            elif ext == '.odt':
                text = extract_odt(filepath)
            elif ext == '.doc':
                text = extract_doc(filepath)
            elif ext == '.txt':
                text = extract_txt(filepath)

            if text and text.strip():
                docs.append({"text": text, "source": filename})
                print(f"✓ {len(text)} символов")
            else:
                print("✗ пусто")
        except Exception as e:
            print(f"✗ ошибка: {e}")
    return docs


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python load_documents.py <путь_к_папке>")
        sys.exit(1)
    folder = sys.argv[1]
    docs = load_documents_from_folder(folder)
    with open("documents.pkl", "wb") as f:
        pickle.dump(docs, f)
    print(f"\nСохранено {len(docs)} документов в documents.pkl")

    # Краткий отчёт для проверки
    with open("loaded_summary.txt", "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(f"=== {doc['source']} ===\n{doc['text'][:500]}...\n\n")
    print("Превью сохранено в loaded_summary.txt")