"""Read evaluation and solution schemes and validate reviewed grading entries."""

from decimal import Decimal, InvalidOperation
import re
from evaluation_files import extract_marking_table, question_key, read_evaluation_files
from ui_theme import status_chip


QUESTION_HEADER = re.compile(
    r"^[ \t]*(?:(?:question|q\.?)[ \t]*(\d+[a-z]?(?:\([a-z0-9]+\))?)"
    r"[ \t]*[.):–-]?|(\d+[a-z]?)[.)][ \t]+"
    r"(?=(?:define|describe|explain|what|how|why|compare|list|state|calculate|discuss|draw)\b))"
    r"[ \t]*([^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
HEADER_MARKS = re.compile(r"\s*[\[(]?\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)\b\s*[\])]?\s*$", re.I)
TOTAL_MARKS = re.compile(r"^\s*(?:total(?:\s+marks?)?|maximum marks?)\s*[:=|\-]?\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)?\s*$", re.I)
BREAKDOWN_HEADER = re.compile(r"^\s*(?:marks? breakdown|marking breakdown|marking criteria|rubric|marks allocation)\s*:?\s*$", re.I)
CRITERION = re.compile(
    r"^\s*(.+?)\s*(?:[|:–-]\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)?"
    r"|\(\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)\s*\))\s*$",
    re.I,
)
QUESTION_VERB = r"(?:define|describe|explain|what|how|why|compare|list|state|calculate|discuss|draw|identify|illustrate|apply|distinguish|with)"
PAPER_LABEL = re.compile(
    r"(?:(?<!\w)Q?\s*(?P<number>\d{1,3})[.\s|]*)?"
    rf"(?P<part>[a-z])\s*\)[!.'|\s]*(?={QUESTION_VERB}\b)", re.I,
)
PRINTED_CRITERION = re.compile(
    r"^\s*([A-Za-z][^\n|]{1,100}?)\s*[:–-]?\s*(\d+(?:\.\d+)?)\s*marks?\s*$", re.I,
)


def _paper_questions(text: str) -> dict[str, str]:
    """Find readable numbered prompts in a question paper without guessing allocations."""
    questions = {question_key(entry["number"]): entry["question"] for entry in parse_scheme_draft(text)
                 if entry["number"] and entry["question"]}
    number = None
    for line in text.splitlines():
        match = PAPER_LABEL.search(line)
        if not match:
            continue
        number = match["number"] or number
        if number is None:
            continue
        prompt = re.sub(r"\s+", " ", line[match.end():]).strip()
        # OCR often flattens outcome and marks columns into the prompt.
        cells = re.split(r"\s+[|;]\s+", prompt)
        clauses = [cells[0], *[cell for cell in cells[1:] if re.match(rf"^{QUESTION_VERB}\b", cell, re.I)]]
        prompt = " ".join(re.sub(r"([.?!])\s+[a-z]{1,3}$", r"\1", clause).strip() for clause in clauses)
        prompt = re.split(r"\s+\d+\s+\d+\s+", prompt, maxsplit=1)[0]
        prompt = re.sub(r"\s+\d+\s*$", "", prompt).strip(" |!°")
        if len(prompt.split()) >= 4:
            questions[question_key(number + match["part"])] = prompt
    return questions


def _parse_marking_rows(rows: list[dict], paper_text: str) -> list[dict]:
    questions = _paper_questions(paper_text) if paper_text else {}
    entries = []
    for row in rows:
        lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
        prompt_index = next((i for i, line in enumerate(lines) if re.match(rf"^{QUESTION_VERB}\b", line, re.I)), None)
        prompt = ""
        if prompt_index is not None:
            prompt = lines.pop(prompt_index)
            while (
                not prompt.endswith((".", "?", ":"))
                and prompt_index < len(lines)
                and re.match(r"^(?:[a-z]|(?:Table|Figure) \d)", lines[prompt_index])
                and not PRINTED_CRITERION.fullmatch(lines[prompt_index])
            ):
                prompt += " " + lines.pop(prompt_index)
        paper_prompt = questions.get(row["number"], "")
        if not prompt or not prompt.endswith((".", "?", ":")) and len(paper_prompt) > len(prompt):
            prompt = paper_prompt or prompt
        subparts = []
        for index, line in enumerate(lines[:-1]):
            if re.fullmatch(r"[ivx]+\.", line, re.I):
                subparts.append(lines[index + 1])
        for line in lines:
            each = re.fullmatch(r"(\d+(?:\.\d+)?)\s*marks?\s+each", line, re.I)
            if each and row["total"] and subparts and Decimal(each[1]) * len(subparts) == Decimal(row["total"]):
                prompt += " " + "; ".join(subparts) + "."
                break
        else:
            each = None

        criteria = []
        answers = []
        for line in lines:
            criterion = PRINTED_CRITERION.fullmatch(line)
            if criterion:
                label = criterion[1].rstrip(" :-")
                criteria.append(f"{label} | {criterion[2]}")
            elif len(line) > 2:
                answers.append(line)
        if each and not criteria:
            criteria = [f"{subpart} | {each[1]}" for subpart in subparts]
        image_text = row["image_text"]
        if len(" ".join(answers).split()) < 25 and image_text:
            answers.append(image_text)
        entries.append({
            "number": row["number"], "question": prompt, "answer": "\n".join(answers),
            "total": row["total"], "breakdown": "\n".join(criteria),
            "source_page": row["source_page"],
        })
    return entries


def parse_scheme_draft(text: str) -> list[dict]:
    """Suggest fields from recognizable print layouts and keep the OCR text available for review."""
    headers = list(QUESTION_HEADER.finditer(text))
    if not headers:
        return [{"number": "", "question": "", "answer": text, "total": "", "breakdown": ""}]

    entries = []
    for index, header in enumerate(headers):
        number = header[1] or header[2]
        question = header[3].strip()
        total_match = HEADER_MARKS.search(question)
        total = total_match[1] if total_match else ""
        if total_match:
            question = question[:total_match.start()].strip()
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        answer_lines = []
        breakdown = []
        inside_breakdown = False
        for line in text[header.end():end].splitlines():
            total_line = TOTAL_MARKS.fullmatch(line)
            if total_line:
                total = total_line[1]
                continue
            if BREAKDOWN_HEADER.fullmatch(line):
                inside_breakdown = True
                continue
            criterion = CRITERION.fullmatch(line)
            if criterion and (inside_breakdown or "|" in line or re.search(r"\bmarks?\b", line, re.I)):
                breakdown.append(f"{criterion[1].strip()} | {criterion[2] or criterion[3]}")
                if inside_breakdown:
                    continue
            answer_lines.append(line)
        answer = re.sub(r"^\s*(?:model\s+)?answer\s*:\s*", "", "\n".join(answer_lines), flags=re.I).strip()
        entries.append({
            "number": number, "question": question, "answer": answer,
            "total": total, "breakdown": "\n".join(breakdown),
        })
    return entries


def merge_scheme_and_solutions(scheme_text: str, solution_text: str) -> list[dict]:
    """Pair separately uploaded solutions with marking criteria by question number."""
    scheme = parse_scheme_draft(scheme_text) if scheme_text else []
    if not solution_text:
        return scheme
    for solution in parse_scheme_draft(solution_text):
        question = solution["question"]
        if question and not (
            question.endswith("?")
            or re.match(r"^(?:define|describe|explain|what|how|why|compare|list|state|calculate|discuss|draw)\b", question, re.I)
        ):
            solution["answer"] = "\n".join(part for part in (question, solution["answer"]) if part)
            solution["question"] = ""
        identifier = question_key(solution["number"])
        matches = [entry for entry in scheme if identifier and question_key(entry["number"]) == identifier]
        if len(matches) == 1:
            entry = matches[0]
            entry["question"] = entry["question"] or solution["question"]
            entry["answer"] = solution["answer"] or entry["answer"]
            entry["total"] = entry["total"] or solution["total"]
            entry["breakdown"] = entry["breakdown"] or solution["breakdown"]
        else:
            scheme.append(solution)
    return scheme


def _marks(value: str) -> Decimal:
    marks = Decimal(value.strip())
    if not marks.is_finite() or not Decimal("0") < marks <= Decimal("1000") or marks != marks.quantize(Decimal(".01")):
        raise ValueError
    return marks


def confirm_scheme(entries: list[dict]) -> list[dict]:
    """Validate required fields, unique question numbers, and exact allocated totals."""
    if not entries:
        raise ValueError("Include at least one question.")
    confirmed = []
    seen = set()
    for index, entry in enumerate(entries, start=1):
        number, question, answer = (entry[field].strip() for field in ("number", "question", "answer"))
        label = f"Question {number}" if number else f"Entry {index}"
        missing = [name for name, value in (("question number", number), ("question text", question),
                   ("complete model answer", answer)) if not value]
        if missing:
            raise ValueError(f"{label}: fill in {', '.join(missing)} in the review.")
        identifier = question_key(number)
        if identifier in seen:
            raise ValueError(f"{label}: each question number must be unique.")
        seen.add(identifier)
        try:
            total = _marks(entry["total"])
        except (InvalidOperation, ValueError):
            raise ValueError(f"{label}: enter valid positive total marks with up to two decimal places.") from None
        components = []
        allocated = Decimal("0")
        for line in entry["breakdown"].splitlines():
            if not line.strip():
                continue
            criterion, separator, value = line.rpartition("|")
            try:
                if not separator or not criterion.strip():
                    raise ValueError
                marks = _marks(value)
            except (InvalidOperation, ValueError):
                raise ValueError(f"{label}: enter one criterion per line in the format Criterion | 2.5.") from None
            components.append({"component": criterion.strip(), "marks": float(marks)})
            allocated += marks
        if not components or allocated != total:
            raise ValueError(f"{label}: breakdown adds to {allocated:g}, but the total is {total:g} marks.")
        confirmed.append({
            "number": number, "question": question, "target_marks": float(total), "model_answer": answer,
            "scheme": {"components": components, "confirmed_upload": True},
        })
    return confirmed


def render_scheme_upload() -> list[dict]:
    """Render the upload and review controls in the evaluation screen."""
    import streamlit as st

    with st.expander("Upload evaluation and solution schemes"):
        st.caption("A combined scheme and solutions file is enough. Add the question paper if the scheme omits any question text.")
        scheme_files = st.file_uploader(
            "Evaluation scheme or combined scheme", type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True, key="scheme_photos",
        )
        solution_files = st.file_uploader(
            "Separate solution scheme (optional)", type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True, key="solution_scheme_files",
        )
        question_paper_files = st.file_uploader(
            "Question paper (optional)", type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True, key="grading_question_paper",
        )
        if st.button("Read scheme files", disabled=not (scheme_files or solution_files)):
            try:
                with st.spinner("Reading marking criteria and model solutions..."):
                    scheme_text = read_evaluation_files(scheme_files)
                    solution_text = read_evaluation_files(solution_files)
                    paper_text = read_evaluation_files(question_paper_files)
                    rows = extract_marking_table(scheme_files)
                    if rows and not solution_files:
                        draft = _parse_marking_rows(rows, paper_text)
                    else:
                        draft = merge_scheme_and_solutions(scheme_text, solution_text)
                        questions = _paper_questions(paper_text) if paper_text else {}
                        for entry in draft:
                            entry["question"] = entry["question"] or questions.get(question_key(entry["number"]), "")
                st.session_state.scheme_draft = draft
                st.session_state.scheme_raw_text = "\n\n".join(part for part in (scheme_text, solution_text, paper_text) if part)
                st.session_state.scheme_draft_revision = st.session_state.get("scheme_draft_revision", 0) + 1
            except ValueError as error:
                st.error(str(error))

        draft = st.session_state.get("scheme_draft", [])
        if draft:
            status_chip("Needs review", "warning", "Check the extracted scheme and confirm any edits.")
            revision = st.session_state.scheme_draft_revision
            if st.checkbox("Show original extracted scheme text", key="show_scheme_ocr"):
                st.text(st.session_state.scheme_raw_text)
            st.caption("Edit the full answer and enter one criterion per line, for example Definition | 2.")
            if any(entry.get("source_page") for entry in draft):
                st.info("Check the scheme pages for diagrams, handwritten steps, and missing or partial marks breakdowns before confirming.")
            reviewed = []
            for index, entry in enumerate(draft):
                key = f"scheme_{revision}_{index}"
                st.markdown(f"**Question entry {index + 1}**")
                if entry.get("source_page"):
                    st.caption(f"Marking scheme page {entry['source_page']}")
                number_col, marks_col, include_col = st.columns(3)
                number = number_col.text_input("Question number", value=entry["number"], key=f"{key}_number")
                total = marks_col.text_input("Total marks", value=entry["total"], key=f"{key}_total")
                include = include_col.checkbox("Include", value=True, key=f"{key}_include")
                question = st.text_area("Question", value=entry["question"], height=100, key=f"{key}_question")
                answer = st.text_area("Complete model answer", value=entry["answer"], height=140, key=f"{key}_answer")
                breakdown = st.text_area("Marks breakdown", value=entry["breakdown"], height=100, key=f"{key}_breakdown")
                if include:
                    reviewed.append(dict(number=number, total=total, question=question, answer=answer, breakdown=breakdown))
            if st.button("Add another question"):
                draft.append(dict(number="", total="", question="", answer="", breakdown=""))
                st.rerun()
            if st.button("Confirm marking scheme", type="primary"):
                try:
                    confirmed = confirm_scheme(reviewed)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.confirmed_scheme = confirmed
                    st.session_state.confirmed_scheme_revision = st.session_state.get("confirmed_scheme_revision", 0) + 1
                    st.session_state.current_evaluation = None
                    st.session_state.current_paper_evaluation = None

        confirmed = st.session_state.get("confirmed_scheme", [])
        if confirmed:
            status_chip("Confirmed", "success", f"Marking scheme ready for {len(confirmed)} question(s) in this session.")
            if st.button("Remove confirmed scheme"):
                st.session_state.confirmed_scheme = []
                st.rerun()
    return st.session_state.get("confirmed_scheme", [])
