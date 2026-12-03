"""
RAGather — Harvester / Downloader

Responsible for fetching raw content from URLs:
  - Direct download for static content (PDFs, DOCX, plain HTML)
  - Playwright print-to-PDF for dynamic / JS-heavy websites
  - Worker queue pattern (sequential processing to avoid OOM)
  - 1 GB per-file processing limit
"""

import asyncio
import mimetypes
import re
import tempfile
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx

from shared.config import (
    MAX_FILE_SIZE_BYTES,
    PLAYWRIGHT_TIMEOUT,
    RAW_DIR,
)
from shared.schemas import ApprovedSource, SourceType
from shared.utils import setup_logger

logger = setup_logger("harvester.dl")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _classify_source_type(url: str, content_type: str = "") -> SourceType:
    """Determine the SourceType from URL extension or HTTP Content-Type."""
    path = urlparse(url).path.lower()
    if path.endswith(".pdf") or "pdf" in content_type:
        return SourceType.PDF
    if path.endswith(".docx") or "wordprocessingml" in content_type:
        return SourceType.DOCX
    if path.endswith(".txt"):
        return SourceType.TXT
    # Default to HTML for web pages
    return SourceType.HTML


def _safe_filename(url: str) -> str:
    """Create a filesystem-safe filename from a URL."""
    parsed = urlparse(url)
    name = parsed.netloc + parsed.path
    # Replace non-alphanumeric chars with underscores
    name = re.sub(r"[^a-zA-Z0-9]", "_", name)
    # Collapse multiple underscores, strip leading/trailing
    name = re.sub(r"_+", "_", name).strip("_")
    return name[:120]  # Truncate to avoid path length issues


# ─── Direct Download ────────────────────────────────────────────────────────

async def download_direct(
    url: str,
    output_dir: Path = RAW_DIR,
    timeout: float = 60.0,
) -> Optional[Path]:
    """
    Download a file directly via HTTP GET.

    Returns the local path to the downloaded file, or None if the download
    failed or exceeded the size limit.
    """
    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(timeout),
            headers={"User-Agent": "RAGather-Harvester/1.0"},
        ) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")
                source_type = _classify_source_type(url, content_type)

                # Determine file extension
                ext_map = {
                    SourceType.PDF: ".pdf",
                    SourceType.DOCX: ".docx",
                    SourceType.TXT: ".txt",
                    SourceType.HTML: ".html",
                    SourceType.UNKNOWN: ".bin",
                }
                ext = ext_map.get(source_type, ".html")

                filename = _safe_filename(url) + ext
                output_path = output_dir / filename
                output_dir.mkdir(parents=True, exist_ok=True)

                total_bytes = 0
                with open(output_path, "wb") as f:
                    async for chunk in response.aiter_bytes(chunk_size=65_536):
                        total_bytes += len(chunk)
                        if total_bytes > MAX_FILE_SIZE_BYTES:
                            logger.warning(
                                f"File exceeds 1 GB limit, aborting: {url}"
                            )
                            f.close()
                            output_path.unlink(missing_ok=True)
                            return None
                        f.write(chunk)

                logger.info(
                    f"Downloaded {total_bytes:,} bytes → {output_path.name}"
                )
                return output_path

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP {e.response.status_code} for {url}: {e}")
    except Exception as e:
        logger.error(f"Download failed for {url}: {e}")
    return None


# ─── Playwright Renderer ────────────────────────────────────────────────────

async def render_with_playwright(
    url: str,
    output_dir: Path = RAW_DIR,
    timeout_ms: int = PLAYWRIGHT_TIMEOUT,
) -> Optional[Path]:
    """
    Use Playwright to render a JS-heavy page and save it as PDF.

    Falls back to saving raw HTML if PDF rendering fails.
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        logger.error(
            "Playwright not installed. Run: pip install playwright && playwright install chromium"
        )
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(url)

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)

            # Try PDF first (best for Docling conversion later)
            pdf_path = output_dir / f"{filename}.pdf"
            try:
                await page.pdf(path=str(pdf_path))
                file_size = pdf_path.stat().st_size
                if file_size > MAX_FILE_SIZE_BYTES:
                    logger.warning(
                        f"Rendered PDF exceeds 1 GB limit: {url}"
                    )
                    pdf_path.unlink(missing_ok=True)
                    await browser.close()
                    return None
                logger.info(
                    f"Rendered to PDF ({file_size:,} bytes) → {pdf_path.name}"
                )
                await browser.close()
                return pdf_path
            except Exception as pdf_err:
                logger.warning(
                    f"PDF rendering failed, falling back to HTML: {pdf_err}"
                )

            # Fallback: save full HTML
            html_path = output_dir / f"{filename}.html"
            content = await page.content()
            content_bytes = content.encode("utf-8")
            if len(content_bytes) > MAX_FILE_SIZE_BYTES:
                logger.warning(f"HTML content exceeds 1 GB limit: {url}")
                await browser.close()
                return None
            html_path.write_bytes(content_bytes)
            logger.info(
                f"Saved HTML ({len(content_bytes):,} bytes) → {html_path.name}"
            )
            await browser.close()
            return html_path

    except Exception as e:
        logger.error(f"Playwright rendering failed for {url}: {e}")
    return None


# ─── Public Interface ───────────────────────────────────────────────────────

async def fetch_source(
    source: ApprovedSource,
    output_dir: Path = RAW_DIR,
    use_playwright_for_html: bool = True,
) -> Optional[Path]:
    """
    Fetch a single approved source.

    Strategy:
      - PDF / DOCX / TXT → direct download
      - HTML → Playwright render-to-PDF if available, else direct download
    """
    logger.info(f"Fetching: {source.url} (type={source.source_type})")

    if source.source_type in (SourceType.PDF, SourceType.DOCX, SourceType.TXT):
        return await download_direct(source.url, output_dir)

    # HTML or unknown — try Playwright first for JS-heavy sites
    if use_playwright_for_html:
        result = await render_with_playwright(source.url, output_dir)
        if result:
            return result
        logger.info(f"Playwright unavailable/failed, falling back to direct download")

    return await download_direct(source.url, output_dir)


async def fetch_all_sources(
    sources: list[ApprovedSource],
    output_dir: Path = RAW_DIR,
    use_playwright_for_html: bool = True,
) -> list[tuple[ApprovedSource, Optional[Path]]]:
    """
    Sequentially fetch all sources (worker queue pattern to avoid OOM).

    Returns a list of (source, local_path) tuples.
    """
    results: list[tuple[ApprovedSource, Optional[Path]]] = []
    for i, source in enumerate(sources, 1):
        logger.info(f"[{i}/{len(sources)}] Processing: {source.title}")
        path = await fetch_source(source, output_dir, use_playwright_for_html)
        results.append((source, path))
    return results
