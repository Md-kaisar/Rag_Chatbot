"""
document_loader.py
------------------
Handles loading and chunking of all supported file formats:
PDF, DOCX, PPTX, TXT, JSON, CSV
"""

import os
import json
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".pptx", ".txt", ".json", ".csv"]


def load_pdf(file_bytes: bytes, filename: str) -> list:
    from pypdf import PdfReader
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": filename, "page": i + 1}
            ))
    return docs


def load_docx(file_bytes: bytes, filename: str) -> list:
    import io
    from docx import Document as DocxDocument
    doc = DocxDocument(io.BytesIO(file_bytes))
    full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return [Document(page_content=full_text, metadata={"source": filename})]


def load_pptx(file_bytes: bytes, filename: str) -> list:
    import io
    from pptx import Presentation
    prs = Presentation(io.BytesIO(file_bytes))
    docs = []
    for i, slide in enumerate(prs.slides):
        text = ""
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": filename, "slide": i + 1}
            ))
    return docs


def load_txt(file_bytes: bytes, filename: str) -> list:
    text = file_bytes.decode("utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": filename})]


def load_json(file_bytes: bytes, filename: str) -> list:
    data = json.loads(file_bytes.decode("utf-8"))
    text = json.dumps(data, indent=2)
    return [Document(page_content=text, metadata={"source": filename})]


def load_csv(file_bytes: bytes, filename: str) -> list:
    import io
    df = pd.read_csv(io.BytesIO(file_bytes))
    text = df.to_string(index=False)
    return [Document(page_content=text, metadata={"source": filename})]


LOADER_MAP = {
    ".pdf":  load_pdf,
    ".docx": load_docx,
    ".pptx": load_pptx,
    ".txt":  load_txt,
    ".json": load_json,
    ".csv":  load_csv,
}


def load_file(file_bytes: bytes, filename: str) -> list:
    """Dispatch to the correct loader based on file extension."""
    ext = os.path.splitext(filename)[-1].lower()
    loader = LOADER_MAP.get(ext)
    if not loader:
        raise ValueError(f"Unsupported file format: {ext}")
    return loader(file_bytes, filename)


def chunk_documents(docs: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(docs)