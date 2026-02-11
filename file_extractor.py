import os
from typing import Optional


def extract_text_from_file(path: str) -> str:
    """Extract text from a .pdf or .txt file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    _, ext = os.path.splitext(path.lower())
    if ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    if ext == ".pdf":
        try:
            from markitdown import MarkItDown
        except ImportError as exc:
            raise ImportError(
                "markitdown is required for PDF extraction. Install it with: uv pip install markitdown"
            ) from exc

        md = MarkItDown()
        result = md.convert(path)
        return result.text_content or ""

    raise ValueError("Unsupported file type. Only .pdf and .txt are supported.")
