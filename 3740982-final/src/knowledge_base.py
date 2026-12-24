"""Section-aware segmentation of the curated knowledge base."""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

from .config import ROOT


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    title: str
    category: str
    service: str
    text: str

    def payload(self):
        return asdict(self)


def load_documents(path: Path = ROOT / "data" / "knowledge_base.json"):
    docs = json.loads(path.read_text(encoding="utf-8"))
    if len({doc["doc_id"] for doc in docs}) != len(docs):
        raise ValueError("Duplicate document IDs")
    return docs


def chunk_documents(documents, overlap_words=18):
    """Each authored section is a coherent chunk with preceding boundary context."""
    chunks = []
    for doc in documents:
        sections = [section.strip() for section in doc["content"].split("\n\n") if section.strip()]
        previous = ""
        for index, section in enumerate(sections, 1):
            prefix = " ".join(previous.split()[-overlap_words:]) if overlap_words else ""
            text = f'{doc["title"]}\n{prefix}\n{section}'.strip()
            chunks.append(Chunk(doc["doc_id"], f'{doc["doc_id"]}-{index:02d}', doc["title"],
                                doc["category"], doc["service"], text))
            previous = section
    return chunks
