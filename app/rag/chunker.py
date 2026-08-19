"""Markdown-aware document chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """表示一个切分后的文档片段。"""

    id: str
    source: str
    title: str
    heading: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """把一段长文本切成多个片段。"""

    paragraphs = [
        item.strip() 
        for item in re.split(r"\n\s*\n", text) 
        if item.strip()
    ]

    pieces: list[str] = []
    current = ""

    for paragraph in paragraphs:
        new_length = len(current) + len(paragraph) + 2

        # 当前片段放不下新段落时，先保存当前片段
        if current and new_length > max_chars:
            pieces.append(current)

            # 将上一片段末尾的一部分放进下一个片段
            prefix = current[-overlap:] if overlap else ""
            current = f"{prefix}\n\n{paragraph}".strip()
        else:
            current = f"{current}\n\n{paragraph}".strip()

            # 单个段落本身超过最大长度时继续切分
        while len(current) > max_chars:
            pieces.append(current[:max_chars])
             # max_chars-overlap可以保留重叠内容
            current = current[max_chars - overlap :].strip()

    if current:
        pieces.append(current)

    return pieces


def chunk_markdown(path: Path, max_chars: int = 500, overlap: int = 60) -> list[Chunk]:
    """读取一个Markdown文档并切分。"""

    if max_chars <= overlap:
        raise ValueError("max_chars必须大于overlap")

    if overlap < 0:
        raise ValueError("overlap不能小于0")
    
    content = path.read_text(encoding="utf-8")

    # 获取一级标题
    title_match = re.search(
        r"^#\s+(.+)$", 
        content, 
        re.MULTILINE
    )

    title = (
        title_match.group(1).strip() 
        if title_match 
        else path.stem
    )

    # 按二级标题切分章节
    sections = re.split(
        r"(?=^##\s+)",
        content,
        flags=re.MULTILINE,
    )

    chunks: list[Chunk] = []

    for section in sections:
        heading_match = re.match(
            r"^##\s+(.+?)\s*$",
            section,
            re.MULTILINE,
        )

        heading = (
            heading_match.group(1).strip()
            if heading_match
            else title
        )

        # 删除Markdown标题，只保留正文
        body = re.sub(
            r"^#{1,2}\s+.+?\s*$",
            "",
            section,
            flags=re.MULTILINE,
        ).strip()

        if not body:
            continue

        parts = _split_text(
            text=body,
            max_chars=max_chars,
            overlap=overlap,
        )

        for part_number, part in enumerate(parts):
            # 把标题放入Chunk文本，提升检索效果
            chunk_text = f"{title}\n{heading}\n{part}"

            # 根据内容生成稳定的Chunk ID
            raw_id = (
                f"{path.name}:"
                f"{heading}:"
                f"{part_number}:"
                f"{part}"
            )

            chunk_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()[:20]

            chunks.append(
                Chunk(
                    id=chunk_id,
                    source=path.name,
                    title=title,
                    heading=heading,
                    text=chunk_text,
                )
            )

    return chunks


def load_knowledge(
    directory: Path,
    **chunk_options: int,
) -> list[Chunk]:
    """加载目录下的所有Markdown文档。"""

    chunks: list[Chunk] = []

    for path in sorted(directory.glob("*.md")):
        document_chunks = chunk_markdown(
            path,
            **chunk_options,
        )
        chunks.extend(document_chunks)

    return chunks
