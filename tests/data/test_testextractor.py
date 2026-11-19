import json

import fitz
import pytest
import torch
from docx import Document

from litgpt.data.text_extractor import convert_to_txt
from litgpt.data.text_files import TextFiles

LINES = ["line one", "line two"]
EXPECTED = "line one\nline two"


def make_pdf(path, lines):
    pdf = fitz.open()
    page = pdf.new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 72 + 20 * i), line)
    pdf.save(path)
    pdf.close()


def make_docx(path, lines):
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    doc.save(path)


def make_html(path, lines):
    body = "".join(f"<p>{line}</p>" for line in lines)
    path.write_text(f"<html><body>{body}</body></html>", encoding="utf-8")


def make_txt(path, lines):
    path.write_text("\n".join(lines), encoding="utf-8")


MAKERS = [
    ("sample.pdf", make_pdf),
    ("report.docx", make_docx),
    ("page.html", make_html),
    ("notes.txt", make_txt),
]


class MockTokenizer:
    bos_id = 0

    def encode(self, text, bos=True, eos=False):
        return torch.tensor([self.bos_id] + [ord(c) for c in text])


@pytest.mark.parametrize(("filename", "make_file"), MAKERS)
def test_convert_to_txt(tmp_path, filename, make_file):
    input_file = tmp_path / filename
    make_file(input_file, LINES)

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file == tmp_path / "converted" / f"{input_file.stem}.txt"
    assert output_file.read_text(encoding="utf-8") == EXPECTED


def test_convert_to_txt_cleans_whitespace(tmp_path):
    input_file = tmp_path / "messy.txt"
    input_file.write_text("  first  \n\n\n   \n  second\n", encoding="utf-8")

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == "first\nsecond"


def test_convert_to_txt_creates_output_folder(tmp_path):
    input_file = tmp_path / "notes.txt"
    make_txt(input_file, LINES)
    output_dir = tmp_path / "a" / "b" / "converted"
    assert not output_dir.exists()

    convert_to_txt(input_file, output_dir)

    assert output_dir.is_dir()


def test_convert_to_txt_unsupported_type(tmp_path):
    bad_file = tmp_path / "notes.xyz"
    bad_file.write_text("hi", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type: .xyz"):
        convert_to_txt(bad_file, tmp_path / "converted")


def test_converted_files_work_with_textfiles(tmp_path):
    converted_dir = tmp_path / "converted"
    for filename, make_file in MAKERS:
        input_file = tmp_path / filename
        make_file(input_file, LINES)
        convert_to_txt(input_file, converted_dir)

    datamodule = TextFiles(train_data_path=converted_dir, num_workers=1)
    datamodule.connect(max_seq_length=2, tokenizer=MockTokenizer())
    datamodule.prepare_data()

    for split in ("train", "val"):
        index_json = converted_dir / split / "index.json"
        assert index_json.exists()
        meta = json.loads(index_json.read_text())
        assert meta["config"]["item_loader"] == "TokensLoader"

def make_multipage_pdf(path, pages):
    pdf = fitz.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


@pytest.mark.parametrize(("filename", "make_file"), MAKERS)
@pytest.mark.parametrize("lines", [["only one line"], ["a", "b", "c"], ["first", "second", "third", "fourth"]])
def test_convert_to_txt_line_counts(tmp_path, filename, make_file, lines):
    input_file = tmp_path / filename
    make_file(input_file, lines)

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == "\n".join(lines)


def test_convert_to_txt_multipage_pdf(tmp_path):
    input_file = tmp_path / "long.pdf"
    make_multipage_pdf(input_file, ["page one", "page two", "page three"])

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == "page one\npage two\npage three"


def test_convert_to_txt_empty_file(tmp_path):
    input_file = tmp_path / "empty.txt"
    input_file.write_text("", encoding="utf-8")

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.exists()
    assert output_file.read_text(encoding="utf-8") == ""


def test_convert_to_txt_uppercase_extension(tmp_path):
    input_file = tmp_path / "NOTES.TXT"
    make_txt(input_file, LINES)

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == EXPECTED


def test_convert_to_txt_unicode(tmp_path):
    input_file = tmp_path / "unicode.txt"
    input_file.write_text("café – naïve", encoding="utf-8")

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == "café – naïve"


def test_convert_to_txt_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        convert_to_txt(tmp_path / "missing.txt", tmp_path / "converted")


def test_convert_folder_of_mixed_documents(tmp_path):
    converted_dir = tmp_path / "converted"
    for filename, make_file in MAKERS:
        input_file = tmp_path / filename
        make_file(input_file, LINES)
        convert_to_txt(input_file, converted_dir)

    assert sorted(p.name for p in converted_dir.iterdir()) == ["notes.txt", "page.txt", "report.txt", "sample.txt"]


def test_converted_files_produce_batches(tmp_path):
    converted_dir = tmp_path / "converted"
    for filename, make_file in MAKERS:
        input_file = tmp_path / filename
        make_file(input_file, LINES)
        convert_to_txt(input_file, converted_dir)

    datamodule = TextFiles(train_data_path=converted_dir, num_workers=1)
    datamodule.connect(max_seq_length=2, tokenizer=MockTokenizer())
    datamodule.prepare_data()
    datamodule.setup()

    batches = list(datamodule.train_dataloader())

    assert len(batches) > 0
    for batch in batches:
        assert batch.shape == (1, 3)

def test_convert_to_txt_docx_table(tmp_path):
    input_file = tmp_path / "table.docx"
    doc = Document()
    doc.add_paragraph("before table")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "cell one"
    table.cell(0, 1).text = "cell two"
    doc.save(input_file)

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == "before table\ncell one\ncell two"


def test_convert_to_txt_markdown(tmp_path):
    input_file = tmp_path / "notes.md"
    content = "# Heading\n\nSome **bold** text.\n\n- First\n- Second"
    input_file.write_text(content, encoding="utf-8")

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == content


def test_convert_to_txt_csv(tmp_path):
    input_file = tmp_path / "data.csv"
    content = (
        "Name,Age,Major\n"
        'Jannah,19,"Computer Science"\n'
        "Alex,22,Mathematics"
    )
    input_file.write_text(content, encoding="utf-8")

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == (
        "Name: Jannah\n"
        "Age: 19\n"
        "Major: Computer Science\n\n"
        "Name: Alex\n"
        "Age: 22\n"
        "Major: Mathematics"
    )


def test_convert_to_txt_csv_utf8_bom(tmp_path):
    input_file = tmp_path / "unicode.csv"
    input_file.write_text(
        "Name,City\nJannah,Café",
        encoding="utf-8-sig"
    )

    output_file = convert_to_txt(input_file, tmp_path / "converted")

    assert output_file.read_text(encoding="utf-8") == (
        "Name: Jannah\n"
        "City: Café"
    )
