"""Markdown-aware document chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    heading: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > max_chars:
            pieces.append(current)
            prefix = current[-overlap:] if overlap else ""
            current = f"{prefix}\n\n{paragraph}".strip()
        else:
            current = f"{current}\n\n{paragraph}".strip()
        while len(current) > max_chars:
            pieces.append(current[:max_chars])
            current = current[max_chars - overlap :].strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_markdown(path: Path, max_chars: int = 500, overlap: int = 60) -> list[Chunk]:
    if max_chars <= overlap or overlap < 0:
        raise ValueError("max_chars must be greater than overlap, and overlap cannot be negative")
    content = path.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    sections = re.split(r"(?=^##\s+)", content, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    for section in sections:
        heading_match = re.match(r"^##\s+(.+?)\s*$", section, re.MULTILINE)
        heading = heading_match.group(1).strip() if heading_match else title
        body = re.sub(r"^#{1,2}\s+.+?\s*$", "", section, flags=re.MULTILINE).strip()
        if not body:
            continue
        for part_number, part in enumerate(_split_text(body, max_chars, overlap)):
            text = f"{title}\n{heading}\n{part}"
            raw_id = f"{path.name}:{heading}:{part_number}:{part}"
            chunk_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:20]
            chunks.append(Chunk(chunk_id, path.name, title, heading, text))
    return chunks


def load_knowledge(directory: Path, **chunk_options: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_markdown(path, **chunk_options))
    return chunks
