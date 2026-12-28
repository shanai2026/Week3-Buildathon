import os
import re
import logging
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TARGET_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
DATA_DIR = Path("data")
OUTPUT_MD_PATH = DATA_DIR / "tn_agri_schemes.md"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def clean_markdown(raw_md: str) -> str:
    """Normalize whitespace, remove empty table noise, and clean up headings."""
    lines = raw_md.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Collapse repeated blank lines later; skip pure image markdown noise
        if re.match(r"^!\[.*\]\(.*\)$", stripped):
            continue
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove leftover non-breaking spaces
    text = text.replace("\xa0", " ").strip()
    return text


def scrape_tnau_schemes(url: str = TARGET_URL, output_path: Path = OUTPUT_MD_PATH) -> Path:
    """Scrape TNAU schemes HTML page and save cleaned Markdown to disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Fetching TNAU schemes page: {url}")

    try:
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()
        response.encoding = response.apparent_encoding or "utf-8"
    except requests.RequestException as exc:
        logger.error(f"Failed to fetch URL: {exc}")
        raise RuntimeError(f"Error fetching TNAU URL ({url}): {exc}") from exc

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer", "nav"]):
        tag.decompose()

    # Remove inline layout attributes that clutter table conversion
    for tag in soup.find_all(True):
        for attr in ("style", "bgcolor", "cellpadding", "cellspacing", "border", "width", "height"):
            tag.attrs.pop(attr, None)

    body = soup.body if soup.body else soup

    # Convert HTML to Markdown while preserving tables and headings
    markdown_content = md(
        str(body),
        heading_style="ATX",
        strip=["img", "a"],  # Keeps anchor text without broken relative links
    )

    cleaned_content = clean_markdown(markdown_content)

    final_doc = (
        "# Tamil Nadu Agricultural Schemes (TNAU Agritech Portal)\n\n"
        f"**Source URL:** {url}\n\n"
        "---\n\n"
        f"{cleaned_content}\n"
    )

    output_path.write_text(final_doc, encoding="utf-8")
    logger.info(f"Saved cleaned Markdown ({len(final_doc):,} characters) to {output_path}")
    return output_path


if __name__ == "__main__":
    scrape_tnau_schemes()