"""
DocuMind — Multi-Format Document Ingestion Engine
Extracts structured page-level text, hashes, and rich metadata from PDF, DOCX, TXT, and Markdown files.
Uses PyMuPDF (fitz/pymupdf) for PDFs (with pypdf fallback) and python-docx for DOCX.
"""

import os
import hashlib
import mimetypes
from typing import Dict, Any, List

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


class DocumentLoader:
    """Extracts text, real page boundaries, metadata, and SHA-256 hash from supported documents."""

    def load_file(self, file_path: str, original_filename: str = None) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target document {file_path} does not exist.")

        filename = original_filename or os.path.basename(file_path)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

        file_size = os.path.getsize(file_path)
        content_hash = self._sha256_file(file_path)
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        metadata: Dict[str, Any] = {}
        pages: List[Dict[str, Any]] = []

        if ext == ".pdf":
            pages, metadata = self._load_pdf(file_path)
        elif ext == ".docx":
            pages, metadata = self._load_docx(file_path)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                raw = f.read()
            pages = self._split_plain_text_pages(raw)

        # Combine into canonical text while preserving page markers
        content = "\n\n".join(p["text"] for p in pages if p["text"].strip())
        if not content.strip():
            raise ValueError("No extractable text found in document (it may be empty or a scanned image without OCR).")

        total_pages = max(1, len(pages))
        word_count = len(content.split())
        metadata.setdefault("title", os.path.splitext(filename)[0].replace("_", " ").replace("-", " "))
        metadata["extension"] = ext
        metadata["file_size"] = file_size

        return {
            "filename": filename,
            "file_ext": ext,
            "mime_type": mime_type,
            "file_size": file_size,
            "content_hash": content_hash,
            "content": content,
            "pages": pages,
            "total_pages": total_pages,
            "word_count": word_count,
            "char_count": len(content),
            "metadata": metadata,
        }

    def _sha256_file(self, file_path: str) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _load_pdf(self, file_path: str):
        pages: List[Dict[str, Any]] = []
        metadata: Dict[str, Any] = {}
        try:
            import pymupdf

            with pymupdf.open(file_path) as doc:
                meta = doc.metadata or {}
                for k in ("title", "author", "subject", "keywords", "creator", "creationDate"):
                    if meta.get(k):
                        metadata[k] = str(meta[k])
                for i, page in enumerate(doc):
                    text = (page.get_text("text") or "").strip()
                    pages.append({"page": i + 1, "text": text})
            return pages, metadata
        except ImportError:
            import pypdf

            reader = pypdf.PdfReader(file_path)
            if reader.metadata:
                for k in ("title", "author", "subject"):
                    val = getattr(reader.metadata, k, None)
                    if val:
                        metadata[k] = str(val)
            for i, p in enumerate(reader.pages):
                text = (p.extract_text() or "").strip()
                pages.append({"page": i + 1, "text": text})
            return pages, metadata

    def _load_docx(self, file_path: str):
        import docx

        d = docx.Document(file_path)
        metadata: Dict[str, Any] = {}
        props = d.core_properties
        if props.title:
            metadata["title"] = props.title
        if props.author:
            metadata["author"] = props.author
        if props.subject:
            metadata["subject"] = props.subject
        if props.created:
            metadata["creationDate"] = str(props.created)

        blocks: List[str] = []
        for p in d.paragraphs:
            txt = p.text.strip()
            if txt:
                blocks.append(txt)
        for table in d.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    blocks.append(row_txt)

        full_text = "\n".join(blocks)
        return self._split_plain_text_pages(full_text, words_per_page=350), metadata

    @staticmethod
    def _split_plain_text_pages(text: str, words_per_page: int = 350) -> List[Dict[str, Any]]:
        if not text.strip():
            return [{"page": 1, "text": ""}]
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return [{"page": 1, "text": text.strip()}]

        pages: List[Dict[str, Any]] = []
        buf: List[str] = []
        buf_words = 0
        page_num = 1
        for para in paragraphs:
            pw = len(para.split())
            if buf and buf_words + pw > words_per_page:
                pages.append({"page": page_num, "text": "\n\n".join(buf)})
                page_num += 1
                buf = [para]
                buf_words = pw
            else:
                buf.append(para)
                buf_words += pw
        if buf:
            pages.append({"page": page_num, "text": "\n\n".join(buf)})
        return pages
