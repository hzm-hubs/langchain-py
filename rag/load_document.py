from pathlib import Path

from docx import Document as WordDocument
from langchain_core.documents import Document
from pypdf import PdfReader


def load_local_document(file_path: str) -> list[Document]:
    path = Path(file_path)

    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        print(f"正在处理 PDF 文件：{path}")
        return [
            Document(
                page_content=page.extract_text() or "",
                metadata={
                    "source": str(path),
                    "page": page_number + 1,
                    "file_type": "pdf",
                },
            )
            for page_number, page in enumerate(reader.pages)
            if page.extract_text()
        ]

    if path.suffix.lower() == ".docx":
        word_document = WordDocument(path)
        print(f"正在处理 Word 文件：{path}")
        content = "\n".join(
            paragraph.text
            for paragraph in word_document.paragraphs
            if paragraph.text.strip()
        )
        return [
            Document(
                page_content=content,
                metadata={
                    "source": str(path),
                    "file_type": "docx",
                },
            )
        ]

    raise ValueError("仅支持 .pdf 与 .docx 文件")