"""
RAGather — Harvester / Converter

Converts raw downloaded files (PDF, DOCX, HTML) to Markdown using:
  - Docling (IBM's local parser) for PDFs and DOCX files
  - BeautifulSoup / markdownify fallback for HTML files
  - Preserves table structures and heading hierarchy
"""

import re
from pathlib import Path
from typing import Optional

from shared.schemas import ConversionStatus
from shared.utils import setup_logger

logger = setup_logger("harvester.conv")


# ─── Result Container ───────────────────────────────────────────────────────

class ConversionResult:
    """Holds the result of a file conversion."""

    def __init__(
        self,
        markdown: str = "",
        title: str = "",
        has_tables: bool = False,
        status: ConversionStatus = ConversionStatus.SUCCESS,
        error: str = "",
    ):
        self.markdown = markdown
        self.title = title
        self.has_tables = has_tables
        self.status = status
        self.error = error

    @property
    def word_count(self) -> int:
        return len(self.markdown.split()) if self.markdown else 0


# ─── Docling-based Conversion (PDF / DOCX) ──────────────────────────────────

MAX_DOCLING_OCR_PAGES = 35


def convert_with_docling(file_path: Path) -> ConversionResult:
    """
    Use IBM Docling to convert a PDF or DOCX to Markdown.
    For large PDFs (>35 pages), bypasses heavy OCR to prevent ONNXRuntime std::bad_alloc OOM.
    """
    if file_path.suffix.lower() == ".pdf":
        try:
            import pypdfium2 as pdfium

            pdf_doc = pdfium.PdfDocument(str(file_path))
            num_pages = len(pdf_doc)
            pdf_doc.close()
            if num_pages > MAX_DOCLING_OCR_PAGES:
                logger.info(
                    f"PDF {file_path.name} has {num_pages} pages (>{MAX_DOCLING_OCR_PAGES}) — "
                    f"using fast pypdfium2 text extraction to prevent OCR memory exhaustion"
                )
                return _fallback_pdf_conversion(file_path)
        except Exception:
            pass

    try:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        markdown = result.document.export_to_markdown()

        # Detect tables (Markdown table rows start with |)
        has_tables = bool(re.search(r"^\|.+\|$", markdown, re.MULTILINE))

        # Try to extract title from first heading
        title = _extract_title(markdown) or file_path.stem

        logger.info(
            f"Docling conversion OK: {file_path.name} "
            f"({len(markdown):,} chars, tables={has_tables})"
        )

        return ConversionResult(
            markdown=markdown,
            title=title,
            has_tables=has_tables,
            status=ConversionStatus.SUCCESS,
        )

    except ImportError:
        logger.warning("Docling not installed — falling back to basic extraction")
        return _fallback_pdf_conversion(file_path)

    except Exception as e:
        logger.warning(f"Docling failed for {file_path.name} ({e}) — trying fast PDF fallback")
        if file_path.suffix.lower() == ".pdf":
            fb = _fallback_pdf_conversion(file_path)
            if fb.status != ConversionStatus.FAILED and fb.markdown.strip():
                return fb
        return ConversionResult(
            status=ConversionStatus.FAILED,
            error=str(e),
        )


# ─── HTML → Markdown ────────────────────────────────────────────────────────

def convert_html_to_markdown(file_path: Path) -> ConversionResult:
    """
    Convert an HTML file to Markdown.

    Uses markdownify (preferred) or a basic BeautifulSoup fallback.
    """
    try:
        html_content = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.error(f"Cannot read HTML file {file_path.name}: {e}")
        return ConversionResult(status=ConversionStatus.FAILED, error=str(e))

    # Strategy 1: markdownify
    try:
        import markdownify

        markdown = markdownify.markdownify(
            html_content,
            heading_style="ATX",
            strip=["script", "style", "nav", "footer", "header"],
        )
        markdown = _clean_markdown(markdown)
        has_tables = bool(re.search(r"^\|.+\|$", markdown, re.MULTILINE))
        title = _extract_title_from_html(html_content) or _extract_title(markdown) or file_path.stem

        logger.info(
            f"HTML→MD (markdownify): {file_path.name} "
            f"({len(markdown):,} chars, tables={has_tables})"
        )
        return ConversionResult(
            markdown=markdown,
            title=title,
            has_tables=has_tables,
            status=ConversionStatus.SUCCESS,
        )
    except ImportError:
        pass

    # Strategy 2: BeautifulSoup text extraction
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html_content, "html.parser")

        # Remove non-content elements
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        title = _extract_title_from_html(html_content) or file_path.stem
        text = soup.get_text(separator="\n\n", strip=True)
        markdown = f"# {title}\n\n{text}"
        markdown = _clean_markdown(markdown)

        logger.info(
            f"HTML→MD (BeautifulSoup fallback): {file_path.name} "
            f"({len(markdown):,} chars)"
        )
        return ConversionResult(
            markdown=markdown,
            title=title,
            has_tables=False,  # BS text extraction loses table structure
            status=ConversionStatus.PARTIAL,
        )
    except ImportError:
        pass

    # Strategy 3: raw text with minimal cleanup
    logger.warning(
        f"No HTML parser available, performing raw text extraction: {file_path.name}"
    )
    text = re.sub(r"<[^>]+>", " ", html_content)
    text = re.sub(r"\s+", " ", text).strip()
    return ConversionResult(
        markdown=f"# {file_path.stem}\n\n{text}",
        title=file_path.stem,
        has_tables=False,
        status=ConversionStatus.PARTIAL,
    )


# ─── Plain Text ─────────────────────────────────────────────────────────────

def convert_text_file(file_path: Path) -> ConversionResult:
    """Convert a plain text file to Markdown (wrap in heading + body)."""
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        title = file_path.stem
        markdown = f"# {title}\n\n{text}"
        return ConversionResult(
            markdown=markdown,
            title=title,
            has_tables=False,
            status=ConversionStatus.SUCCESS,
        )
    except Exception as e:
        return ConversionResult(status=ConversionStatus.FAILED, error=str(e))


# ─── Dispatcher ──────────────────────────────────────────────────────────────

def convert_file(file_path: Path) -> ConversionResult:
    """
    Detect file type and dispatch to the appropriate converter.
    """
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return convert_with_docling(file_path)
    elif suffix == ".docx":
        return convert_with_docling(file_path)
    elif suffix in (".html", ".htm"):
        return convert_html_to_markdown(file_path)
    elif suffix == ".txt":
        return convert_text_file(file_path)
    else:
        logger.warning(f"Unknown file type '{suffix}', attempting as text: {file_path.name}")
        return convert_text_file(file_path)


# ─── Private Helpers ─────────────────────────────────────────────────────────

def _extract_title(markdown: str) -> Optional[str]:
    """Extract the first Markdown heading as a title."""
    match = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    return match.group(1).strip() if match else None


def _extract_title_from_html(html: str) -> Optional[str]:
    """Extract <title> tag content from HTML."""
    match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _clean_markdown(md: str) -> str:
    """Post-process Markdown to clean up conversion artifacts."""
    # Collapse 3+ consecutive blank lines to 2
    md = re.sub(r"\n{3,}", "\n\n", md)
    # Remove trailing whitespace on lines
    md = re.sub(r"[ \t]+$", "", md, flags=re.MULTILINE)
    # Ensure file ends with a single newline
    md = md.strip() + "\n"
    return md


def _fallback_pdf_conversion(file_path: Path) -> ConversionResult:
    """
    Basic PDF text extraction fallback when Docling is unavailable.

    Uses PyPDF2 or pdfplumber if available, otherwise fails.
    """
    # Try pdfplumber (better table support)
    try:
        import pdfplumber

        text_parts = []
        has_tables = False
        with pdfplumber.open(str(file_path)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)

                # Check for tables
                tables = page.extract_tables()
                if tables:
                    has_tables = True
                    for table in tables:
                        if table and table[0]:
                            # Convert table to Markdown
                            header = "| " + " | ".join(
                                str(c or "") for c in table[0]
                            ) + " |"
                            sep = "| " + " | ".join(
                                "---" for _ in table[0]
                            ) + " |"
                            rows = []
                            for row in table[1:]:
                                rows.append(
                                    "| " + " | ".join(
                                        str(c or "") for c in row
                                    ) + " |"
                                )
                            text_parts.append(
                                "\n".join([header, sep] + rows)
                            )

        markdown = "\n\n".join(text_parts)
        title = _extract_title(markdown) or file_path.stem
        markdown = f"# {title}\n\n{markdown}"

        return ConversionResult(
            markdown=_clean_markdown(markdown),
            title=title,
            has_tables=has_tables,
            status=ConversionStatus.PARTIAL,
        )
    except ImportError:
        pass

    # Try PyPDF2
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(file_path))
        texts = [page.extract_text() or "" for page in reader.pages]
        markdown = "\n\n".join(texts)
        title = file_path.stem
        markdown = f"# {title}\n\n{markdown}"

        return ConversionResult(
            markdown=_clean_markdown(markdown),
            title=title,
            has_tables=False,
            status=ConversionStatus.PARTIAL,
        )
    except ImportError:
        pass

    # Try pypdfium2 (installed with docling)
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(file_path))
        texts = []
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            txt = textpage.get_text_bounded() or ""
            if txt.strip():
                texts.append(txt.strip())
            textpage.close()
            page.close()
        pdf.close()

        if texts:
            markdown = "\n\n".join(texts)
            title = file_path.stem
            markdown = f"# {title}\n\n{markdown}"
            logger.info(
                f"PDF fallback (pypdfium2) OK: {file_path.name} ({len(markdown):,} chars)"
            )
            return ConversionResult(
                markdown=_clean_markdown(markdown),
                title=title,
                has_tables=False,
                status=ConversionStatus.PARTIAL,
            )
    except Exception as e:
        logger.warning(f"pypdfium2 fallback failed for {file_path.name}: {e}")

    return ConversionResult(
        status=ConversionStatus.FAILED,
        error="No PDF parser available. Install docling, pdfplumber, or PyPDF2.",
    )
