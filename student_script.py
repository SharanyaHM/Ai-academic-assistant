"""Read, review, and assign answers from one student's uploaded script."""

import re

from evaluation_files import question_key, read_evaluation_files
from ui_theme import status_chip


_ANSWER_HEADER = re.compile(
    r"^[ \t]*(?:(?:question|answer|ans|q)\.?[ \t]*(?:no\.?[ \t]*)?"
    r"(\d+(?:\.\d+)*(?:[ \t]*\([a-z]\)|\.[ \t]*[a-z]\)|[a-z])?)(?!\w|\.\d)"
    r"|(\d+[ \t]*(?:\([a-z]\)|\.[ \t]*[a-z]\))))[ \t]*[.:)\-–]?[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_PLAIN_HEADER = re.compile(r"^[ \t]*(\d+(?:\.\d+)*)[.)](?=[ \t]|$)[ \t]*", re.MULTILINE)


def parse_student_script(text: str, *, plain_numbering: bool = False) -> list[dict]:
    """Split explicit question labels and preserve unassigned text for review."""
    headers = list(_ANSWER_HEADER.finditer(text))
    if not headers and plain_numbering:
        headers = list(_PLAIN_HEADER.finditer(text))
    if not headers:
        return [{"number": "", "answer": text.strip()}]

    entries = {}
    for index, header in enumerate(headers):
        number = next(value.strip() for value in header.groups() if value)
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        answer = text[header.end():end].strip()
        key = question_key(number)
        if key not in entries:
            entries[key] = {"number": number, "answer": answer}
        elif answer:
            entries[key]["answer"] = "\n\n".join(part for part in (entries[key]["answer"], answer) if part)

    leading = text[:headers[0].start()].strip()
    reviewed = list(entries.values())
    if leading:
        reviewed.insert(0, {"number": "", "answer": leading, "include": False})
    return reviewed


def confirm_student_answers(entries: list[dict]) -> dict[str, dict]:
    if not entries:
        raise ValueError("Include at least one student answer.")
    answers = {}
    for entry in entries:
        number = entry["number"].strip()
        answer = entry["answer"].strip()
        key = question_key(number)
        if not re.fullmatch(r"\d+(?:\.\d+)*[a-z]?", key):
            raise ValueError("Assign a valid question number to every included answer, such as 1 or 2(a).")
        if not answer:
            raise ValueError(f"Question {number}: enter the answer text or exclude this entry.")
        if key in answers:
            raise ValueError(f"Question {number} appears twice. Keep one entry for each question.")
        answers[key] = {"number": number, "answer": answer}
    return answers


def render_student_script_upload() -> dict[str, dict]:
    import streamlit as st

    with st.expander("Upload a student answer script"):
        st.caption("Upload one student's PDF or JPG/PNG pages in order. Check question numbers and OCR text before grading.")
        files = st.file_uploader(
            "Student answer script", type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True, key="student_script_files",
        )
        plain_numbering = st.checkbox(
            "Split answers by plain numbers (1., 2., …)",
            help="Use this for scripts without labels like Q1. Review the split if answers also contain numbered lists.",
            key="student_script_plain_numbering",
        )
        if st.button("Read student script", disabled=not files):
            try:
                with st.spinner("Reading the student script..."):
                    raw_text = read_evaluation_files(files)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.student_script_raw = raw_text
                st.session_state.student_script_draft = parse_student_script(raw_text, plain_numbering=plain_numbering)
                st.session_state.student_script_draft_revision = st.session_state.get("student_script_draft_revision", 0) + 1

        draft = st.session_state.get("student_script_draft", [])
        if draft:
            status_chip("Needs review", "warning", "Check the extracted script and confirm any edits.")
            if st.checkbox("Show original extracted script text", key="show_student_script_text"):
                st.text(st.session_state.student_script_raw)
            st.caption("Correct the text, assign each answer to its question number, and exclude any other material.")
            revision = st.session_state.student_script_draft_revision
            reviewed = []
            for index, entry in enumerate(draft):
                key = f"script_{revision}_{index}"
                number_col, include_col = st.columns([2, 1])
                number = number_col.text_input("Question number", value=entry["number"], key=f"{key}_number")
                include = include_col.checkbox("Include", value=entry.get("include", True), key=f"{key}_include")
                answer = st.text_area("Student answer text", value=entry["answer"], height=120, key=f"{key}_text")
                if include:
                    reviewed.append({"number": number, "answer": answer})
            if st.button("Add another student answer"):
                draft.append({"number": "", "answer": ""})
                st.rerun()
            if st.button("Confirm student answers", type="primary"):
                try:
                    st.session_state.confirmed_student_answers = confirm_student_answers(reviewed)
                except ValueError as error:
                    st.error(str(error))
                else:
                    _reset_script_evaluations(st)

        confirmed = st.session_state.get("confirmed_student_answers", {})
        if confirmed:
            status_chip("Confirmed", "success", f"{len(confirmed)} student answer(s) ready for grading in this session.")
            if st.button("Remove confirmed student script"):
                st.session_state.confirmed_student_answers = {}
                _reset_script_evaluations(st)
                st.rerun()
    return st.session_state.get("confirmed_student_answers", {})


def _reset_script_evaluations(st):
    st.session_state.student_script_revision = st.session_state.get("student_script_revision", 0) + 1
    st.session_state.current_evaluation = None
    st.session_state.current_paper_evaluation = None
