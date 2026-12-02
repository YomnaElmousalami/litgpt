
import re
from pathlib import Path
import pymupdf4llm


def md_to_txt(md):
    md = re.sub(r"```[^\n]*\n?", "", md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", md)
    md = md.replace("<br>", " ")

    lines = []
    for line in md.splitlines():
        s = line.strip()
        if re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", s):
            continue
        if re.fullmatch(r"([*_]\s*){3,}", s):
            continue
        if s.startswith("|"):
            s = " ".join(c.strip() for c in s.strip("|").split("|") if c.strip())
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"^>\s?", "", s)
        s = re.sub(r"(\*\*|__)(.+?)\1", r"\2", s)
        s = re.sub(r"(?<![\w*])[*_]([^*_\n]+?)[*_](?![\w*])", r"\1", s)
        lines.append(s)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def pdf_to_txt(pdf_path, txt_path):
    md = pymupdf4llm.to_markdown(
        str(pdf_path),
        show_progress=False
    )
    
    txt = md_to_txt(md)

    Path(txt_path).parent.mkdir(parents=True, exist_ok=True)
    Path(txt_path).write_text(txt, encoding="utf-8")

    return txt

# To run on command line: python pdf_to_txt.py input.pdf [output.txt]
# Used to test functionality
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_to_txt.py input.pdf [output.txt]")
        sys.exit(1)

    pdf_path = sys.argv[1]

    if len(sys.argv) >= 3:
        txt_path = sys.argv[2]
    else:
        txt_path = str(Path(pdf_path).with_suffix(".txt"))

    pdf_to_txt(pdf_path, txt_path)

    print(f"Converted successfully: {txt_path}")
