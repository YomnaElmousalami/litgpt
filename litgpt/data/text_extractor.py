
import csv
from pathlib import Path

import pymupdf
from docx import Document
from bs4 import BeautifulSoup


def extract_text(file_path):
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        with pymupdf.open(path) as pdf:
            return "\n".join(page.get_text() for page in pdf)

    elif extension == ".docx":
        doc = Document(path)
        paragraphs = [p.text for p in doc.paragraphs]
        table_cells = [
            cell.text
            for table in doc.tables
            for row in table.rows
            for cell in row.cells
        ]
        return "\n".join(paragraphs + table_cells)

    elif extension == ".html":
        soup = BeautifulSoup(
            path.read_text(encoding="utf-8"),
            "html.parser"
        )
        return soup.get_text(separator="\n")

    elif extension == ".md":
        return path.read_text(encoding="utf-8")

    elif extension == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)

            rows = []
            for row in reader:
                fields = [
                    f"{key.strip()}: {value.strip()}"
                    for key, value in row.items()
                    if key and value and value.strip()
                ]

                if fields:
                    rows.append("\n".join(fields))

            return "\n\n".join(rows)

    elif extension == ".txt":
        return path.read_text(encoding="utf-8")

    else:
        raise ValueError(f"Unsupported file type: {extension}")


def convert_to_txt(input_file, output_folder):
    input_file = Path(input_file)
    output_folder = Path(output_folder)

    output_folder.mkdir(parents=True, exist_ok=True)

    text = extract_text(input_file)

    if input_file.suffix.lower() == ".md":
        text = text.strip()
    elif input_file.suffix.lower() == ".csv":
        text = "\n".join(line.strip() for line in text.splitlines())
    else:
        text = "\n".join(
            line.strip() for line in text.splitlines() if line.strip()
        )

    output_file = output_folder / f"{input_file.stem}.txt"
    output_file.write_text(text, encoding="utf-8")

    return output_file
