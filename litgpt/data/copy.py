
import argparse
import json
import math
import re
import unicodedata

from collections import Counter
from pathlib import Path

import pymupdf


def normalize_text(text):
    """Normalize Unicode and whitespace without destroying paragraphs."""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00ad", "")  # Soft hyphens
    text = text.replace("\x00", "")

    lines = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line)
        line = line.strip()

        if line:
            lines.append(line)
        elif lines and lines[-1] != "":
            lines.append("")

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def get_alphanumeric_count(text):
    return sum(char.isalnum() for char in text)


def extract_page(page, use_ocr=True, language="eng"):
    """
    Extract a PDF page, using OCR when its text layer
    appears empty or insufficient.
    """

    text = page.get_text("text", sort=True)
    ocr_used = False

    # OCR fallback for scanned or nearly empty pages.
    if use_ocr and get_alphanumeric_count(text) < 40:
        try:
            textpage = page.get_textpage_ocr(
                language=language,
                dpi=300,
                full=True,
            )

            ocr_text = page.get_text(
                "text",
                textpage=textpage,
                sort=True,
            )

            if get_alphanumeric_count(ocr_text) > get_alphanumeric_count(text):
                text = ocr_text
                ocr_used = True

        except Exception as exc:
            print(f"OCR warning on page {page.number + 1}: {exc}")

    return normalize_text(text), ocr_used


def normalize_header(line):
    """Normalize a line for repeated header/footer comparison."""

    line = line.lower()
    line = re.sub(r"\d+", "#", line)
    line = re.sub(r"\s+", " ", line)

    return line.strip()


def remove_repeated_headers_footers(pages):
    """
    Detect lines repeated at the beginning or end of pages.

    Only considers the first two and last two non-empty lines.
    """

    if len(pages) < 3:
        return pages

    candidates = []

    for page in pages:
        lines = page.splitlines()
        lines = [line.strip() for line in lines if line.strip()]

        candidates.extend(
            normalize_header(line)
            for line in lines[:2] + lines[-2:]
            if len(line.strip()) > 3
        )

    counts = Counter(candidates)

    threshold = max(3, math.ceil(len(pages) * 0.6))

    repeated = {
        line
        for line, count in counts.items()
        if count >= threshold
    }

    cleaned_pages = []

    for page in pages:
        lines = page.splitlines()
        cleaned = []

        for index, line in enumerate(lines):
            normalized = normalize_header(line)

            is_margin = (
                index < 3
                or index >= len(lines) - 3
            )

            if is_margin and normalized in repeated:
                continue

            cleaned.append(line)

        cleaned_pages.append("\n".join(cleaned).strip())

    return cleaned_pages


def assess_quality(text, pages, ocr_pages):
    """
    Generate diagnostic flags.
    These are warnings, not automatic rejection rules.
    """

    flags = []

    if not text.strip():
        flags.append("empty_document")

    if len(text) < 200:
        flags.append("very_short_document")

    if pages and len(ocr_pages) / len(pages) > 0.5:
        flags.append("high_ocr_dependency")

    if text:
        replacement_ratio = text.count("\ufffd") / len(text)

        if replacement_ratio > 0.001:
            flags.append("encoding_problems")

        alphanumeric_ratio = (
            get_alphanumeric_count(text) / len(text)
        )

        if alphanumeric_ratio < 0.45:
            flags.append("unusual_character_distribution")

    return flags


def extract_pdf(pdf_path, output_path, use_ocr=True, language="eng"):
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)

    page_texts = []
    ocr_pages = []
    errors = []

    with pymupdf.open(pdf_path) as document:

        if document.is_encrypted:
            raise ValueError("Encrypted PDF")

        for page_number, page in enumerate(document):

            try:
                text, used_ocr = extract_page(
                    page,
                    use_ocr=use_ocr,
                    language=language,
                )

                page_texts.append(text)

                if used_ocr:
                    ocr_pages.append(page_number + 1)

            except Exception as exc:
                errors.append({
                    "page": page_number + 1,
                    "error": str(exc),
                })

                page_texts.append("")

        total_pages = len(document)

    # Remove repeated page furniture.
    page_texts = remove_repeated_headers_footers(page_texts)

    # Preserve page boundaries as paragraph separation.
    text = "\n\n".join(
        page for page in page_texts if page.strip()
    )

    text = normalize_text(text)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        text,
        encoding="utf-8",
    )

    flags = assess_quality(
        text,
        page_texts,
        ocr_pages,
    )

    report = {
        "source": str(pdf_path),
        "output": str(output_path),
        "pages": total_pages,
        "characters": len(text),
        "words": len(text.split()),
        "ocr_pages": ocr_pages,
        "failed_pages": errors,
        "quality_flags": flags,
    }

    return report


def process_directory(input_dir, output_dir, use_ocr=True):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    report_path = output_dir / "extraction_report.jsonl"

    pdf_files = sorted(input_dir.rglob("*.pdf"))

    print(f"Found {len(pdf_files)} PDFs.")

    with report_path.open("w", encoding="utf-8") as report_file:

        for index, pdf_path in enumerate(pdf_files, start=1):

            relative_path = pdf_path.relative_to(input_dir)

            output_path = (
                output_dir
                / relative_path.parent
                / f"{relative_path.stem}.txt"
            )

            print(
                f"[{index}/{len(pdf_files)}] "
                f"Processing {pdf_path.name}"
            )

            try:
                result = extract_pdf(
                    pdf_path,
                    output_path,
                    use_ocr=use_ocr,
                )

                result["status"] = "success"

            except Exception as exc:
                result = {
                    "source": str(pdf_path),
                    "status": "failed",
                    "error": str(exc),
                }

            report_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            report_file.flush()

            print(
                f"Status: {result['status']}"
            )

    print("Extraction complete.")
    print(f"Report: {report_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="PDF to TXT corpus extraction"
    )

    parser.add_argument("input_dir")
    parser.add_argument("output_dir")

    parser.add_argument(
        "--no-ocr",
        action="store_true",
    )

    args = parser.parse_args()

    process_directory(
        args.input_dir,
        args.output_dir,
        use_ocr=not args.no_ocr,
    )
