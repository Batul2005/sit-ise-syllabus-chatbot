import os
import re
import json
import shutil
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

SYLLABUS_FILES = {
    "syllabi/year1.pdf": {
        "academic_year": "2024-2025",
        "engineering_year": "First Year",
        "default_sem": "I & II Semester",
        "department": "Common to All Engineering Streams (CSE/ISE Stream Highlighted)",
    },
    "syllabi/year2.pdf": {
        "academic_year": "2026-27 (Batch 2025)",
        "engineering_year": "Second Year",
        "default_sem": "III & IV Semester",
        "department": "Information Science and Engineering",
    },
    "syllabi/year3.pdf": {
        "academic_year": "2026-27 (Batch 2024)",
        "engineering_year": "Third Year",
        "default_sem": "V & VI Semester",
        "department": "Information Science and Engineering",
    },
    "syllabi/year4.pdf": {
        "academic_year": "2026-27 (Batch 2023)",
        "engineering_year": "Fourth Year",
        "default_sem": "VII & VIII Semester",
        "department": "Information Science and Engineering",
    },
}

DB_DIR = "./chroma_syllabus_db"

SEM_SCHEME_PATTERN = re.compile(
    r"SCHEME\s+(?:and\s+SYLLABUS\s+)?OF\s+(VIII|VII|VI|IV|V|III|II|I)\s+SEMESTER",
    re.IGNORECASE,
)
CODE_PATTERN = re.compile(
    r"(?:Sub\.?\s*Code|Course\s*Code)\s*:+\s*\|?\s*([A-Z0-9-]+)", re.IGNORECASE
)
UNIT_PATTERN = re.compile(
    r"^\|?\s*(UNIT|Module)\s*[-–]?\s*(V|IV|III|II|I|1|2|3|4|5)\b\s*[:\-–]?\s*(.*)$",
    re.IGNORECASE,
)
LAB_HEADER_PATTERN = re.compile(
    r"^\|?\s*(List\s+of\s+(?:Laboratory\s+)?(?:Experiments|Programs)|"
    r"Laboratory\s+Experiments|Lab\s+[Ee]xercises|Lab\s+Experiments|"
    r"Programming\s+(?:Assignments|Exercises)|Tutorials(?:\s*\(.*?\))?)\s*:?\s*$",
    re.IGNORECASE,
)
EXP_START_PATTERN = re.compile(
    r"^\|?\s*(?:Lab\s+)?(\d{1,2}[A-C]?)\s*[\.\)]\s*(.*)$"
)
PART_PATTERN = re.compile(r"^\|?\s*(PART\s*[-–]?\s*[AB])\b", re.IGNORECASE)

NOISE_PATTERNS = [
    re.compile(r"^Siddaganga Institute of Technology, Tumakuru.*", re.IGNORECASE),
    re.compile(r"^Applicable for the academic year.*", re.IGNORECASE),
    re.compile(r"^Batch:\s*\d{4}$", re.IGNORECASE),
    re.compile(r"^Dept\.?\s*of\s*Information\s*Science.*", re.IGNORECASE),
]


def clean_line(line: str) -> str:
    text = line.strip()
    for pat in NOISE_PATTERNS:
        if pat.match(text):
            return ""
    return text


def detect_stream(eng_year: str, title: str, code: str) -> str:
    if eng_year != "First Year":
        return "ISE"
    t = title.lower()
    c = code.upper()
    if "computer science" in t or "cse" in t or c in {"MATS1", "MATS2", "PHYS", "CHES", "ESCF6"}:
        return "CSE/ISE"
    if "civil" in t or c in {"MATC1", "MATC2", "PHYC", "CHEC", "ESCF2"}:
        return "Civil"
    if "mechanical" in t or c in {"MATM1", "MATM2", "PHYM", "CHEM", "ESCF5"}:
        return "Mechanical"
    if "electrical" in t or "eee" in t or c in {"MATE1", "MATE2", "PHYE", "CHEE", "ESCF3"}:
        return "EEE/ECE"
    return "All Streams"


def extract_course_title(lines_before_contact: list[str]) -> str:
    candidates = []
    for line in reversed(lines_before_contact):
        cleaned = line.lstrip("| ").strip()
        if not cleaned:
            continue
        if any(
            skip in cleaned.lower()
            for skip in [
                "scheme", "syllabus", "semester", "credit", "cie", "see",
                "applicable", "batch", "dept", "siddaganga", "course outcome",
                "mapping", "1: low", "text book", "reference", "professional elective",
                "open elective", "pos", "psos", "avg", "cos", "program outcome"
            ]
        ):
            if candidates:
                break
            continue
        candidates.append(cleaned)
        if len(candidates) >= 2:
            break
    candidates.reverse()
    title = " ".join(candidates).strip()
    title = re.sub(
        r"\s*\((?:IPCC|PCC|PEC|Integrated|Professional Elective.*?)\)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    )
    return title if title else "General Information"


def parse_pdf_hierarchically(file_path: str, cfg: dict) -> list[Document]:
    reader = PdfReader(file_path)
    source_filename = os.path.basename(file_path)
    academic_year = cfg["academic_year"]
    eng_year = cfg["engineering_year"]
    department = cfg["department"]
    current_sem = cfg["default_sem"]

    # Group pages by Course first so every subject is parsed cleanly as a whole unit
    courses = []
    active_course = {
        "subject_name": f"Scheme & Regulations ({current_sem})",
        "course_code": "SCHEME",
        "semester": current_sem,
        "is_scheme": True,
        "entries": [],  # list of (page_num, line)
    }

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        raw_text = page.extract_text() or ""
        lines = [clean_line(l) for l in raw_text.splitlines()]
        lines = [l for l in lines if l]

        # Check semester scheme header
        page_top = " ".join(lines[:8])
        sem_match = SEM_SCHEME_PATTERN.search(page_top)
        if sem_match:
            if active_course["entries"]:
                courses.append(active_course)
            current_sem = f"{sem_match.group(1).upper()} Semester"
            active_course = {
                "subject_name": f"Scheme of Teaching & Examination ({current_sem})",
                "course_code": f"SCHEME_{sem_match.group(1).upper()}",
                "semester": current_sem,
                "is_scheme": True,
                "entries": [],
            }

        # Check start of a new Course ("Contact Hours/Week")
        contact_idx = next(
            (i for i, l in enumerate(lines) if "contact hours" in l.lower()), None
        )
        if contact_idx is not None:
            if active_course["entries"]:
                courses.append(active_course)
            title = extract_course_title(lines[:contact_idx])
            top_block = "\n".join(lines[: min(len(lines), 18)])
            code_match = CODE_PATTERN.search(top_block)
            code = code_match.group(1).strip() if code_match else "GENERAL"
            active_course = {
                "subject_name": title,
                "course_code": code,
                "semester": current_sem,
                "is_scheme": False,
                "entries": [],
            }

        for line in lines:
            active_course["entries"].append((page_num, line))

    if active_course["entries"]:
        courses.append(active_course)

    # Convert each Course into structured Parent + Child chunks
    documents = []
    chunk_counter = 0

    def make_doc(
        parent_id: str,
        course: dict,
        stream: str,
        section_type: str,
        unit_number: str,
        unit_title: str,
        topic: str,
        exp_number: str,
        pages: set[int],
        body_text: str,
    ):
        nonlocal chunk_counter
        body = body_text.strip()
        if len(body) < 35:
            return
        chunk_counter += 1
        cid = f"{course['course_code']}_{section_type}_{chunk_counter}"
        sorted_p = sorted(pages)
        page_str = f"{sorted_p[0]}" if len(sorted_p) == 1 else f"{sorted_p[0]}-{sorted_p[-1]}"

        context_banner = (
            f"Academic Year: {academic_year} | Engineering Year: {eng_year} | "
            f"Semester: {course['semester']} | Department: {department} ({stream}) | "
            f"Subject: {course['subject_name']} ({course['course_code']}) | "
            f"Section: {section_type.upper()}"
        )
        if unit_number:
            context_banner += f" | Unit: {unit_number} ({unit_title})"
        if exp_number:
            context_banner += f" | Experiment #{exp_number}"
        context_banner += f" | Source: {source_filename}, Page {page_str}"

        documents.append(
            Document(
                page_content=f"[{context_banner}]\n{body}",
                metadata={
                    "chunk_id": cid,
                    "parent_id": parent_id,
                    "academic_year": academic_year,
                    "department": department,
                    "stream": stream,
                    "engineering_year": eng_year,
                    "semester": course["semester"],
                    "subject_name": course["subject_name"],
                    "course_code": course["course_code"],
                    "unit_number": unit_number or "",
                    "unit_title": unit_title or "",
                    "section_type": section_type,
                    "topic": topic or "",
                    "experiment_number": exp_number or "",
                    "source_filename": source_filename,
                    "page_number": page_str,
                },
            )
        )

    for course in courses:
        stream = detect_stream(eng_year, course["subject_name"], course["course_code"])
        parent_id = f"PARENT_{eng_year.replace(' ', '_')}_{course['course_code']}"

        if course["is_scheme"]:
            all_p = {p for p, _ in course["entries"]}
            scheme_text = "\n".join(l for _, l in course["entries"])
            make_doc(
                parent_id, course, stream, "scheme", "", "Scheme Table",
                "Teaching & Examination Scheme", "", all_p, scheme_text
            )
            continue

        # Parse course lines into: Overview/Outcomes/Books, Units I-V, and Individual Lab Experiments
        mode = "overview"
        current_unit_num = ""
        current_unit_title = ""
        current_part = ""
        current_exp_num = ""

        buf_lines = []
        buf_pages = set()

        def flush_section():
            nonlocal buf_lines, buf_pages
            if not buf_lines:
                return
            text = "\n".join(buf_lines)
            if mode == "overview":
                make_doc(
                    parent_id, course, stream, "overview", "", "Course Overview, Outcomes & Textbooks",
                    "Objectives, Outcomes & Textbooks", "", buf_pages, text
                )
            elif mode == "unit":
                # Keep full unit together as a complete parent unit chunk
                make_doc(
                    parent_id, course, stream, "theory", current_unit_num, current_unit_title,
                    current_unit_title, "", buf_pages, text
                )
            elif mode == "lab":
                exp_label = f"{current_part} - Exp {current_exp_num}".strip(" -") if current_exp_num else "Lab Overview"
                make_doc(
                    parent_id, course, stream, "laboratory", "", "Laboratory Experiments",
                    exp_label, exp_label, buf_pages, text
                )
            buf_lines = []
            buf_pages = set()

        for page_num, line in course["entries"]:
            cleaned = line.lstrip("| ").strip()

            # Check Unit boundary
            u_match = UNIT_PATTERN.match(line)
            if u_match:
                flush_section()
                mode = "unit"
                current_unit_num = f"Unit {u_match.group(2).upper()}"
                current_unit_title = u_match.group(3).strip() or current_unit_num
                buf_lines.append(cleaned)
                buf_pages.add(page_num)
                continue

            # Check Lab section start
            if LAB_HEADER_PATTERN.match(line):
                flush_section()
                mode = "lab"
                current_part = ""
                current_exp_num = ""
                buf_lines.append(cleaned)
                buf_pages.add(page_num)
                continue

            # Inside Lab section: split each numbered experiment into its own child chunk
            if mode == "lab":
                part_match = PART_PATTERN.match(line)
                if part_match:
                    flush_section()
                    current_part = part_match.group(1).upper()
                    current_exp_num = ""
                    buf_lines.append(cleaned)
                    buf_pages.add(page_num)
                    continue

                # Stop lab mode if Course Outcomes or Textbooks start after labs
                if re.match(r"^(?:TEXT\s*BOOKS|REFERENCE\s*BOOKS|Course\s+Outcomes)\s*:?", cleaned, re.IGNORECASE):
                    flush_section()
                    mode = "overview"
                    buf_lines.append(cleaned)
                    buf_pages.add(page_num)
                    continue

                exp_match = EXP_START_PATTERN.match(line)
                if exp_match:
                    num_candidate = exp_match.group(1)
                    # Guard against matching standalone hours like "28 Hours"
                    if "hour" not in cleaned.lower():
                        flush_section()
                        current_exp_num = num_candidate
                        buf_lines.append(cleaned)
                        buf_pages.add(page_num)
                        continue

            # If Unit title was on the line immediately after "UNIT I"
            if mode == "unit" and len(buf_lines) == 1 and current_unit_title == current_unit_num:
                current_unit_title = cleaned

            buf_lines.append(cleaned)
            buf_pages.add(page_num)

        flush_section()

    return documents


def build_vector_db():
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
        print("Cleared old vector database.")

    all_docs = []
    for file_path, cfg in SYLLABUS_FILES.items():
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found. Skipping.")
            continue
        print(f"Structuring {file_path} ({cfg['engineering_year']})...")
        docs = parse_pdf_hierarchically(file_path, cfg)
        print(f"  -> Created {len(docs)} hierarchical parent/child chunks.")
        all_docs.extend(docs)

    print(f"\nTotal structured chunks: {len(all_docs)}")
    print("Generating embeddings and persisting to ChromaDB...")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )
    print(f"Done! Vector database saved at {DB_DIR}")


if __name__ == "__main__":
    build_vector_db()