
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
    text = text.replace("\u00ad", "")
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


# ---------------------------------------------------------
# Text extraction
# ---------------------------------------------------------

def text_quality(text):
    """Estimate whether extracted text is usable, not merely nonempty."""

    if not text.strip():
        return 0

    total = len(text)
    alphanumeric = get_alphanumeric_count(text)
    words = re.findall(r"\b[\w'-]+\b", text)

    alpha_ratio = alphanumeric / total
    replacement_ratio = text.count("\ufffd") / total

    suspicious = sum(
        not (c.isalnum() or c.isspace() or c in ".,;:!?()[]{}'\"-–—/%&+")
        for c in text
    ) / total

    return (
        alpha_ratio * 100
        + min(len(words), 100) * 0.2
        - replacement_ratio * 100
        - suspicious * 50
    )


def extract_page(page, use_ocr=True, language="eng"):
    """Extract text and use OCR when the existing text looks unreliable."""

    text = page.get_text("text", sort=True)
    original_text = normalize_text(text)
    ocr_used = False

    if use_ocr:
        # Don't trust a text layer simply because it contains characters.
        should_ocr = (
            get_alphanumeric_count(original_text) < 40
            or text_quality(original_text) < 65
        )

        if should_ocr:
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

                ocr_text = normalize_text(ocr_text)

                if text_quality(ocr_text) > text_quality(original_text):
                    text = ocr_text
                    ocr_used = True
                else:
                    text = original_text

            except Exception as exc:
                print(
                    f"OCR warning on page {page.number + 1}: {exc}"
                )
                text = original_text

    return normalize_text(text), ocr_used


# ---------------------------------------------------------
# Table extraction
# ---------------------------------------------------------

def table_to_markdown(rows):
    """Convert extracted table rows into Markdown."""

    if not rows:
        return ""

    def clean_cell(cell):
        if cell is None:
            return ""

        cell = str(cell)
        cell = cell.replace("\\", "\\\\")
        cell = cell.replace("|", "\\|")
        cell = re.sub(r"\s+", " ", cell)

        return cell.strip()

    normalized_rows = [
        [clean_cell(cell) for cell in row]
        for row in rows
    ]

    column_count = max(
        len(row) for row in normalized_rows
    )

    if column_count == 0:
        return ""

    normalized_rows = [
        row + [""] * (column_count - len(row))
        for row in normalized_rows
    ]

    header = normalized_rows[0]
    separator = ["---"] * column_count

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]

    for row in normalized_rows[1:]:
        lines.append(
            "| " + " | ".join(row) + " |"
        )

    return "\n".join(lines)


def extract_tables(page):
    """
    Extract tables independently.

    IMPORTANT:
    This function never modifies the page's
    original extracted text.
    """

    extracted_tables = []
    warnings = []

    try:
        finder = page.find_tables()

        for table_index, table in enumerate(
            finder.tables,
            start=1,
        ):
            try:
                rows = table.extract()

                if not rows:
                    continue

                markdown = table_to_markdown(rows)

                if not markdown:
                    continue

                extracted_tables.append({
                    "table_number": table_index,
                    "bbox": list(table.bbox),
                    "rows": rows,
                    "markdown": markdown,
                    "row_count": len(rows),
                    "column_count": max(
                        len(row) for row in rows
                    ),
                })

            except Exception as exc:
                warnings.append(
                    f"Table {table_index}: {exc}"
                )

    except Exception as exc:
        warnings.append(
            f"Table detection warning: {exc}"
        )

    return extracted_tables, warnings


# ---------------------------------------------------------
# Header/footer removal
# ---------------------------------------------------------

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
        lines = [
            line.strip()
            for line in lines
            if line.strip()
        ]

        candidates.extend(
            normalize_header(line)
            for line in lines[:2] + lines[-2:]
            if len(line.strip()) > 3
        )

    counts = Counter(candidates)

    threshold = max(
        3,
        math.ceil(len(pages) * 0.6)
    )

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

        cleaned_pages.append(
            "\n".join(cleaned).strip()
        )

    return cleaned_pages


# ---------------------------------------------------------
# Quality assessment
# ---------------------------------------------------------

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
        replacement_ratio = (
            text.count("\ufffd") / len(text)
        )

        if replacement_ratio > 0.001:
            flags.append("encoding_problems")

        alphanumeric_ratio = (
            get_alphanumeric_count(text) / len(text)
        )

        if alphanumeric_ratio < 0.45:
            flags.append(
                "unusual_character_distribution"
            )

    return flags


# ---------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------

def extract_pdf(
    pdf_path,
    output_path,
    use_ocr=True,
    language="eng",
    tables_output_path=None,
):
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)

    page_texts = []
    ocr_pages = []
    errors = []
    warnings = []

    all_tables = []

    with pymupdf.open(pdf_path) as document:

        if document.is_encrypted:
            raise ValueError("Encrypted PDF")

        total_pages = len(document)

        for page_number, page in enumerate(document):

            try:
                # TEXT EXTRACTION
                text, used_ocr = extract_page(
                    page,
                    use_ocr=use_ocr,
                    language=language,
                )

                # TABLE EXTRACTION
                tables, table_warnings = extract_tables(page)

                page_texts.append(text)

                warnings.extend(
                    f"Page {page_number + 1}: {warning}"
                    for warning in table_warnings
                )

                if used_ocr:
                    ocr_pages.append(page_number + 1)

                for table in tables:
                    all_tables.append({
                        "source": str(pdf_path),
                        "page": page_number + 1,
                        **table,
                    })

            except Exception as exc:
                errors.append({
                    "page": page_number + 1,
                    "error": str(exc),
                })

                page_texts.append("")

    # PAGE JOINING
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

    # Write tables to a separate JSONL file.
    if tables_output_path is not None:
        tables_output_path = Path(tables_output_path)

        tables_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tables_output_path.open(
            "w",
            encoding="utf-8",
        ) as table_file:

            for table in all_tables:
                table_file.write(
                    json.dumps(
                        table,
                        ensure_ascii=False,
                    ) + "\n"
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

        # TABLE METADATA
        "tables_detected": len(all_tables),
        "pages_with_tables": sorted({
            table["page"]
            for table in all_tables
        }),
        "table_warnings": warnings,
    }

    report["_page_texts"] = page_texts
    return report


# ---------------------------------------------------------
# Directory processing
# ---------------------------------------------------------

def process_directory(
    input_dir,
    output_dir,
    use_ocr=True,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        output_dir / "extraction_report.jsonl"
    )

    tables_dir = output_dir / "tables"

    pdf_files = sorted(
        input_dir.rglob("*.pdf")
    )

    print(f"Found {len(pdf_files)} PDFs.")

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as report_file:

        for index, pdf_path in enumerate(
            pdf_files,
            start=1,
        ):

            relative_path = pdf_path.relative_to(
                input_dir
            )

            output_path = (
                output_dir
                / relative_path.parent
                / f"{relative_path.stem}.txt"
            )

            tables_output_path = (
                tables_dir
                / relative_path.parent
                / f"{relative_path.stem}.jsonl"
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
                    tables_output_path=tables_output_path,
                )

                result["status"] = "success"

            except Exception as exc:
                result = {
                    "source": str(pdf_path),
                    "status": "failed",
                    "error": str(exc),
                }

            report_file.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                ) + "\n"
            )

            report_file.flush()

            print(
                f"Status: {result['status']}"
            )

            if result["status"] == "success":
                print(
                    f"Tables detected: "
                    f"{result['tables_detected']}"
                )

    print("Extraction complete.")
    print(f"Report: {report_path}")
    print(f"Tables: {tables_dir}")


# ---------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------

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
