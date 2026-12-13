import re
import tiktoken
from langchain_core.documents import Document

_ENCODING = tiktoken.get_encoding("cl100k_base")

# Fejezetcím minta: pl. "1.  Introduction", "9.5.  Sending Hello packets", "Appendix A.  Formats"
SECTION_HEADER_RE = re.compile(
    r"^\s{0,4}(?P<sec_id>(?:\d+(?:\.\d+)*|(?:Appendix\s+)?[A-Z](?:\.\d+)+|Appendix\s+[A-Z]|[A-Z](?=\.\s{2,})))\.?\s+(?P<sec_title>[A-Z][^\n]{2,95})$"
)

# Tartalomjegyzék sorok kiszűrése (pl. "1.1. Protocol Overview ........ 4")
TOC_LINE_RE = re.compile(r"\.{4,}\s*\d+\s*$")

# RFC oldal lábléc és fejléc minták
PAGE_FOOTER_RE = re.compile(r"^.*\[Page\s+\d+\]\s*$", re.IGNORECASE)
PAGE_HEADER_RE = re.compile(
    r"^(?:RFC\s+\d+|Internet Engineering Task Force|Network Working Group|Request for Comments:\s*\d+).*$",
    re.IGNORECASE,
)

SKIP_SECTION_TITLES = {
    "status of this memo",
    "copyright notice",
    "table of contents",
    "acknowledgements",
    "acknowledgments",
    "author's address",
    "authors' addresses",
}

def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))

def strip_rfc_headers_and_footers(raw_text: str) -> str:
    cleaned_lines: list[str] = []
    skip_next_header = False

    for line in raw_text.splitlines():
        if "\x0c" in line:
            skip_next_header = True
            line = line.replace("\x0c", "")
            if not line.strip():
                continue

        if PAGE_FOOTER_RE.match(line):
            continue

        if skip_next_header:
            if not line.strip():
                continue
            if PAGE_HEADER_RE.match(line.strip()):
                skip_next_header = False
                continue
            skip_next_header = False
        cleaned_lines.append(line.rstrip())

    # Több mint 2 egymást követő üres sor összevonása, az ASCII diagramok behúzásának megtartásával
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines))
    return result.strip()

def parse_rfc_sections(cleaned_text: str) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_id = "0"
    current_title = "Abstract and Overview"
    buffer: list[str] = []

    for line in cleaned_text.splitlines():
        if TOC_LINE_RE.search(line):
            continue

        match = SECTION_HEADER_RE.match(line)
        if match:
            sec_title = match.group("sec_title").strip()
            sec_id = match.group("sec_id").strip()

            # Előző szekció mentése, ha van érdemi tartalma
            body = "\n".join(buffer).strip()
            if body and current_title.lower() not in SKIP_SECTION_TITLES:
                sections.append(
                    {
                        "section_id": current_id,
                        "section_title": current_title,
                        "content": body,
                    }
                )

            current_id = sec_id
            current_title = sec_title
            buffer = []
        else:
            buffer.append(line)

    last_body = "\n".join(buffer).strip()
    if last_body and current_title.lower() not in SKIP_SECTION_TITLES:
        sections.append(
            {
                "section_id": current_id,
                "section_title": current_title,
                "content": last_body,
            }
        )
    return sections

def _split_long_paragraph(paragraph: str, max_tokens: int) -> list[str]:
    if count_tokens(paragraph) <= max_tokens:
        return [paragraph]

    lines = paragraph.splitlines()
    pieces: list[str] = []
    current: list[str] = []
    current_tok = 0

    for line in lines:
        line_tok = count_tokens(line)
        if current and current_tok + line_tok > max_tokens:
            pieces.append("\n".join(current))
            current = [line]
            current_tok = line_tok
        else:
            current.append(line)
            current_tok += line_tok

    if current:
        pieces.append("\n".join(current))
    return pieces

def chunk_rfc_sections(
    sections: list[dict[str, str]],
    rfc_number: str,
    protocol: str,
    target_tokens: int = 550,
    max_tokens: int = 650,
    overlap_tokens: int = 80,
) -> list[Document]:
    documents: list[Document] = []

    for sec in sections:
        sec_id = sec["section_id"]
        sec_title = sec["section_title"]
        header_prefix = f"[{rfc_number} | {protocol} | Section {sec_id}: {sec_title}]\n"

        raw_paragraphs = [p.strip("\n") for p in sec["content"].split("\n\n") if p.strip()]
        paragraphs: list[str] = []
        for p in raw_paragraphs:
            paragraphs.extend(_split_long_paragraph(p, max_tokens - count_tokens(header_prefix)))

        chunks_text: list[str] = []
        current_paras: list[str] = []
        current_tokens = count_tokens(header_prefix)

        for para in paragraphs:
            para_tokens = count_tokens(para)
            if current_paras and (current_tokens + para_tokens > max_tokens):
                chunks_text.append(header_prefix + "\n\n".join(current_paras))

                # 80 tokenes átfedés visszatartása az előző bekezdésekből
                overlap_paras: list[str] = []
                overlap_acc = 0
                for prev in reversed(current_paras):
                    pt = count_tokens(prev)
                    if overlap_acc + pt <= overlap_tokens:
                        overlap_paras.insert(0, prev)
                        overlap_acc += pt
                    else:
                        break

                current_paras = overlap_paras + [para]
                current_tokens = count_tokens(header_prefix) + overlap_acc + para_tokens
            else:
                current_paras.append(para)
                current_tokens += para_tokens

                if current_tokens >= target_tokens:
                    chunks_text.append(header_prefix + "\n\n".join(current_paras))
                    overlap_paras = []
                    overlap_acc = 0
                    for prev in reversed(current_paras):
                        pt = count_tokens(prev)
                        if overlap_acc + pt <= overlap_tokens:
                            overlap_paras.insert(0, prev)
                            overlap_acc += pt
                        else:
                            break
                    current_paras = overlap_paras
                    current_tokens = count_tokens(header_prefix) + overlap_acc

        if current_paras:
            final_text = header_prefix + "\n\n".join(current_paras)
            if not chunks_text or final_text != chunks_text[-1]:
                chunks_text.append(final_text)

        for idx, text in enumerate(chunks_text):
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "rfc_number": rfc_number,
                        "protocol": protocol,
                        "section_id": sec_id,
                        "section_title": sec_title,
                        "chunk_index": idx,
                        "citation_tag": f"({rfc_number}, Section {sec_id})",
                    },
                )
            )

    return documents