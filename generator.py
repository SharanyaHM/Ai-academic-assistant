import re
from typing import List, Dict, Any, Optional
from config import answer_word_budget, calibrate_scheme_components
from diagram_engine import DiagramEngine
from pdf_figures import FIGURE, find_matching_pdf_subsection
from structured_output import StructuredOutputPipeline

NOT_ENOUGH_INFO_MSG = "The uploaded PDF does not contain enough relevant information to answer this question."


RUNNING_HEADER = re.compile(
    r"(?m)^(?:[ \t]*\d{1,4}[^\S\n]*\n)?[ \t]*(?:CHAPTER\s+[0-9]+|PART[ \t]+[A-Z]+)"
    r"(?:[ \t]+[A-Z][A-Z \t&-]*(?:[ \t]+\d{1,4})?)?[^\S\n]*\n"
    r"(?:[ \t]*(?:[A-Z][A-Z \t&-]{4,}|\d{1,4})[^\S\n]*\n){0,2}"
)
SECTION_HEADING = re.compile(r"(?m)^[ \t]*\d+(?:\.\d+)+[.)]?[^\S\n]+([A-Z][^\n.!?]{2,79})[^\S\n]*$")
SECTION_END_ON_PAGE = re.compile(
    r"(?m)^[ \t]*(?:[A-Z][a-z]+(?: [A-Z][a-z]+)?(?:[ \t]+\([^)\n]+\))?:\u2002"
    r"|[0-9]{1,2}[ \t]+[A-Za-z][^\n]{15,}$|(?:Figure|Fig\.)\s+\d+)"
)
EXAMPLE_START = re.compile(r"^(?:to illustrate\b|for (?:example|instance)\b|consider\b)", re.I)
EXAMPLE_STAGES = (
    ("Requirements analysis", r"^during requirements (?:engineering|analysis)\b"),
    ("Architectural design", r"^during architectural design\b"),
    ("Component-level design", r"^component[- ]level design begins\b"),
)


def _subsection_prose(chunks):
    """Join body text across PDF page breaks while removing marginal text."""
    parts = []
    for chunk in chunks:
        text = RUNNING_HEADER.sub("", chunk["text"]).strip()
        lines = text.splitlines()
        # A figure block can contribute many short lines of labels.
        if len(lines) >= 12 and sum(len(line.split()) <= 4 for line in lines) > len(lines) * 0.75:
            continue
        text = re.split(r"(?m)^[ \t]*\d{1,2}[ \t]+[A-Z][^\n]+$", text, maxsplit=1)[0].strip()
        text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=[a-z])", "", text)
        text = re.sub(r"(?<=[.!?])\d{1,2}(?=\s+[A-Z])", "", text)
        text = re.sub(r"(?<=\w)\d{1,2}(?=\s+(?:shown|discussed|described)\b)", "", text)
        if text:
            parts.append(" ".join(text.split()))
    return " ".join(parts)


def _format_exam_answer(points, question, marks, section_text):
    """Group selected evidence into an introduction, main explanation, and supported example."""
    if not points:
        return _format_answer_markdown("", question, marks, 0)
    body = [f"**Question:** {question}", f"**Marks:** {marks}", "**Answer:**", "### Introduction"]
    body.append(f"{points[0]}.")
    example_start = next((i for i, point in enumerate(points[1:], 1) if EXAMPLE_START.match(point)), len(points))
    if example_start > 1:
        body.append("### Main explanation")
        body.extend(f"{index}. {point}." for index, point in enumerate(points[1:example_start], 1))
    if example_start < len(points):
        example_text_start = section_text.find(points[example_start])
        reference = FIGURE.search(section_text, example_text_start) if example_text_start >= 0 else None
        body.append(f"### Worked example — {reference[0]}" if reference else "### Worked example")
        example = points[example_start:]
        stage_indices = [
            next((i for i, point in enumerate(example) if re.search(pattern, point, re.I)), None)
            for _, pattern in EXAMPLE_STAGES
        ]
        if all(index is not None for index in stage_indices) and sorted(set(stage_indices)) == stage_indices:
            body.extend(f"{point}." for point in example[:stage_indices[0]])
            table = ["| Stage | Explanation |", "| --- | --- |"]
            for (stage, _), first, last in zip(EXAMPLE_STAGES, stage_indices, stage_indices[1:] + [len(example)]):
                details = " ".join(f"{point}." for point in example[first:last]).replace("|", r"\|")
                table.append(f"| **{stage}** | {details} |")
            body.append("\n".join(table))
        else:
            body.extend(f"{index}. {point}." for index, point in enumerate(example, example_start))
    body.append(f"**Points Generated:** {len(points)}")
    return "\n\n".join(body)


def _matching_section(question, retrieved, document_chunks):
    """Expand a retrieved exact heading into its local section in the same PDF."""
    match = re.fullmatch(
        r"(?:explain|describe|define|what (?:is|are))\s+(?:the\s+)?"
        r"(?:concept of\s+)?([\w][\w -]{1,70})[?.!]?",
        question.strip(),
        flags=re.I,
    )
    if not match:
        return []
    topic = " ".join(match[1].lower().split())
    for anchor in retrieved:
        anchor_id = anchor.get("chunk_id")
        doc_id = anchor.get("doc_id")
        page = anchor.get("page")
        if not (doc_id and isinstance(anchor_id, int) and isinstance(page, int)):
            continue
        headings = list(SECTION_HEADING.finditer(anchor["text"]))
        start = next((heading for heading in headings if " ".join(heading[1].lower().split()) == topic), None)
        if start is None:
            continue
        ranks = {
            chunk["chunk_id"]: chunk for chunk in retrieved
            if chunk.get("doc_id") == doc_id and "chunk_id" in chunk
        }
        pages = {chunk.get("page") for chunk in ranks.values()}
        next_page_chunks = [
            chunk for chunk in document_chunks
            if chunk.get("doc_id") == doc_id and chunk.get("page") == page + 1
        ]
        if any(re.search(r"\b" + re.escape(topic) + r"\b", chunk["text"], re.I) for chunk in next_page_chunks):
            pages.add(page + 1)
        scoped = []
        skipped_page = None
        candidates = {
            chunk["chunk_id"]: chunk for chunk in document_chunks
            if chunk.get("doc_id") == doc_id and isinstance(chunk.get("chunk_id"), int)
            and chunk.get("page") in pages and page <= chunk["page"] <= page + 1
            and anchor_id <= chunk["chunk_id"] <= anchor_id + 11
        }
        candidates.update({anchor_id: anchor})
        previous_id = anchor_id - 1
        for chunk_id, chunk in sorted(candidates.items()):
            if chunk_id != previous_id + 1:
                break
            previous_id = chunk_id
            if chunk["page"] == skipped_page:
                continue
            text = chunk["text"][start.end():] if chunk_id == anchor_id else chunk["text"]
            next_heading = SECTION_HEADING.search(text)
            if next_heading:
                text = text[:next_heading.start()]
            boundary = SECTION_END_ON_PAGE.search(text)
            if boundary:
                footnote = re.match(r"\s*(\d+)\s", boundary.group())
                text = text[:boundary.start()]
                if footnote:
                    text = re.sub(r"(?<=[.!?])" + footnote[1] + r"\s*$", "", text)
                skipped_page = chunk["page"]
            text = RUNNING_HEADER.sub("", text).strip()
            if text:
                scoped.append({**chunk, **ranks.get(chunk_id, {}), "text": text})
            if next_heading and (not boundary or next_heading.start() < boundary.start()):
                break
        if scoped:
            return scoped
    return []


def _clean_answer_text(text: str) -> str:
    """Remove PDF/model encoding debris without changing ordinary punctuation."""
    text = str(text or "")
    replacements = {
        "\ufffd": " ", "\u0000": " ", "â€™": "'", "â€˜": "'",
        "â€œ": '"', "â€": '"', "â€“": "–", "â€”": "—", "â€¦": "…",
        "Â ": " ", "Â": "",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()


def _format_answer_markdown(answer: str, question: str, marks: int,
                            generated_count: int) -> str:
    """Normalize model output into one readable, sequential point per Markdown block."""
    answer = _clean_answer_text(answer)
    # Model output may contain the header already; rebuild it consistently.
    body = re.sub(r"(?im)^\s*\*{0,2}(?:question|marks):?\*{0,2}\s*:?[ \t]*[^\n]*(?:\n|$)", "", answer)
    body = re.sub(r"(?im)^\s*\*{0,2}answer:?\*{0,2}\s*:?[ \t]*", "", body)
    body = re.sub(r"(?m)^\s*(?:📌\s*)?\*{0,2}Points Generated\*{0,2}.*$", "", body)
    body = body.strip()

    # Read only list markers at the start of a line. Numbers in citations
    # such as "(Chapter 8)" belong to the point text.
    markers = list(re.finditer(r"(?m)^[ \t]*(\d{1,3})[.)][ \t]+", body))
    points = []
    leading = ""
    if markers:
        leading = body[:markers[0].start()].strip(" \n:-")
        for index, marker in enumerate(markers):
            start = marker.end()
            end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
            content = re.sub(r"\s+", " ", body[start:end]).strip(" \n")
            content = re.sub(r"\s*(?:\*{0,2})?(?:Points Generated|Sources?):.*$", "", content, flags=re.I).strip()
            if content:
                points.append(content)

    lines = [f"**Question:** {question}", "", f"**Marks:** {marks}", "", "**Answer:**"]
    if leading:
        lines.extend(["", f"**Introduction:** {leading}"])
    if points:
        for number, point in enumerate(points, 1):
            # Keep the point once, without deriving a bold heading from its
            # opening words (which repeated and visually over-emphasized them).
            point = re.sub(r"\*\*(.*?)\*\*", r"\1", point)
            lines.extend(["", f"{number}. {point}"])
    elif body:
        # Preserve unnumbered/table responses (notably existing comparison tables).
        lines.extend(["", body])
    display_count = len(points) if points else generated_count
    lines.extend(["", f"**Points Generated:** {display_count}"])
    return "\n".join(lines)

STOP_WORDS = {
    "what", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "this", "these", "those", "there", "here", "some", "any", "which", "that", "their",
    "can", "will", "would", "should", "could", "also", "than", "then", "when", "where",
    "explain", "describe", "discuss", "with", "neat", "diagram", "and", "the", "for",
    "from", "concept", "write", "short", "note", "notes",
    "define", "how", "does", "give", "brief", "state", "list", "illustrate",
    "working", "mechanism", "using", "based", "marks", "mark", "explain", "key"
}

class AcademicAnswerGenerator:
    """
    Intelligent Answer and Marking Scheme Generator.
    Produces exam-ready, mark-calibrated answers with transparent scoring rubrics
    and labeled architectural/workflow diagrams, strictly grounded in uploaded PDF documents.
    Transforms raw extracted text into structured, typed, user-friendly responses.
    """

    def generate_scheme_and_answer(self, question: str, marks: int, context_chunks: List[Dict[str, Any]],
                                   *, generate_diagram: bool = True,
                                   document_chunks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Main entry point for generating mark-appropriate answer, marking scheme rubric,
        and conceptual diagram strictly grounded in the provided context_chunks.
        """
        # If no context chunks were retrieved, immediately indicate lack of information
        if not context_chunks:
            return {
                "question": question,
                "marks": marks,
                "scheme": {
                    "target_marks": marks,
                    "components": [
                        {"component": "Relevance & Content Verification", "marks": marks}
                    ],
                    "total_allocated": marks
                },
                "answer_markdown": NOT_ENOUGH_INFO_MSG,
                "word_budget": answer_word_budget(marks),
                "generated_points_count": 0,
                "structured_output": {
                    "schema_version": "2.0",
                    "topic": question,
                    "content_type": "conceptual_definition",
                    "domain": "Academic Repository",
                    "executive_summary": NOT_ENOUGH_INFO_MSG,
                    "key_entities": [],
                    "sections": [],
                    "technical_attributes": {},
                    "missing_or_uncertain_fields": ["All required content is absent from the selected document."],
                    "examiner_takeaways": ["Verify that your question is covered in the active document."]
                },
                "is_structured": False,
                "diagram_code": "",
                "diagram_needed": False,
                "diagram_title": "",
                "diagram_message": None,
                "tips_for_full_marks": [
                    "Ensure the question is directly covered in the uploaded course materials."
                ],
                "sources": [],
                "has_sufficient_context": False
            }

        diagram_needed = DiagramEngine.should_include_diagram(question, marks, context_chunks=context_chunks)

        document_chunks = document_chunks or context_chunks
        active_ids = {chunk.get("doc_id") for chunk in context_chunks if chunk.get("doc_id")}
        subsection = find_matching_pdf_subsection(question, document_chunks, active_ids)
        section = subsection or _matching_section(question, context_chunks, document_chunks)
        result = self._generate_with_synthesis_engine(
            question, marks, section or context_chunks, diagram_needed,
            section_focused=bool(section), ordered_subsection=bool(subsection),
        )
        code, title, message = (None, None, None)
        if diagram_needed and generate_diagram:
            code, title, message = DiagramEngine.generate_diagram_from_context(question, context_chunks)
        result.update(
            diagram_code=code or "", diagram_needed=bool(code),
            diagram_title=title or "", diagram_message=message,
        )
        return result

    def _extract_grounded_points(self, question: str, marks: int, usable_sentences: List[str],
                                 context_chunks: List[Dict[str, Any]], *, section_focused: bool = False,
                                 ordered_subsection: bool = False) -> List[str]:
        """
        Selects grounded points in priority order within the answer length guide.
        Prioritizes definition for define questions, comparative points for compare questions,
        and ensures no duplicate, boilerplate header, or fabricated statements.
        """
        word_budget = answer_word_budget(marks)
        q_lower = question.lower()
        q_keywords = [w for w in re.findall(r'\b[a-zA-Z]{3,}\b', q_lower) if w not in STOP_WORDS]
        broad_terms = {
            'algorithm', 'system', 'process', 'approach', 'method', 'concept',
            'structure', 'scheme', 'technique', 'types', 'type', 'functions',
            'function', 'memory', 'management',
            'hardware', 'storage', 'data', 'working', 'mechanism', 'difference',
            'differences', 'compare', 'between', 'advantages', 'disadvantages'
        }
        topic_keywords = [word for word in q_keywords if word not in broad_terms] or q_keywords

        # Identify Question Type
        if any(w in q_lower for w in ["calculate", "compute", "solve", "numerical", "find"]):
            q_type = "numerical"
        elif any(w in q_lower for w in ["define", "what is", "meaning of", "concept of"]):
            q_type = "define"
        elif any(w in q_lower for w in ["compare", "difference", "distinguish", "contrast", "vs", "versus"]):
            q_type = "compare"
        elif any(w in q_lower for w in ["list", "state", "enumerate", "name the", "types of"]):
            q_type = "list"
        elif any(w in q_lower for w in ["discuss", "evaluate", "critique"]):
            q_type = "discuss"
        else:
            q_type = "explain"

        institutional_markers = [
            "siddaganga institute of technology",
            "department of computer science",
            "course:",
            "course code",
            "autonomous institution",
            "visvesvaraya",
            "academic year",
            "dr. shivakumara",
            "affiliated to vtu"
        ]

        # 1. Collect candidate statements from context sentences and chunks
        raw_candidates = []
        
        # Helper to clean candidate
        def sanitize_candidate(text: str) -> Optional[str]:
            c = _clean_answer_text(text)
            c = re.sub(r"^[•\uf0b7\uf0a7▪◦\-*]+\s*", "", c).strip()
            # Require whitespace after a list number so section numbers such as
            # 1.2 are not partially stripped into misleading point text.
            c = re.sub(r"^\d{1,3}[.)]\s+", "", c).strip()
            c = re.sub(r"(?m)^\s*\d+\.\d+\s+[^\n]+(?:\n|$)", "", c).strip()
            # Headings and transition fragments are useful retrieval context,
            # but they are not answer points on their own.
            if re.match(r"(?i)^(?:here are|here is|for example,?\s+a\b|features (?:that are )?used to)\b", c):
                return None
            if re.match(r"(?i)^all about\b", c):
                return None
            if re.match(r"(?i)^database management system\s*\(dbms\)\s+introduction to\b", c):
                return None
            if c.rstrip().endswith(":") or c.count("(") > c.count(")"):
                return None
            words = re.findall(r"[A-Za-z][A-Za-z'-]*", c)
            title_case_ratio = (
                sum(word[0].isupper() for word in words) / len(words)
                if words else 0
            )
            if (
                len(words) <= 10
                and title_case_ratio >= 0.7
                and not re.search(r"[:.!?]", c)
            ):
                return None
            # Remove leading institutional boilerplate if any
            for im in institutional_markers:
                if im in c.lower() and len(c) < 140:
                    return None
            # Strip module headers and section titles like "MODULE 2: ... 2.1 ..."
            c = re.sub(r'(?i)^(?:module|unit|chapter)\s*\d+:[^\n]*\n?', '', c).strip()
            # Strip bullets
            if len(c) < 18:
                return None
            if any(im in c.lower() for im in ["siddaganga institute", "visvesvaraya technological", "department of computer"]):
                return None
            return c

        for s in usable_sentences:
            s_clean = s.strip()
            if section_focused and not s_clean.endswith((".", "!", "?", ".”", '."')):
                continue
            san = sanitize_candidate(s_clean)
            if san:
                raw_candidates.append(san)

        # 2. Question-type specific ordering
        ordered_candidates = []
        if ordered_subsection:
            ordered_candidates = raw_candidates
            # Preserve the stages and named interfaces of a worked example
            # when the word budget otherwise runs out midway through it.
            if marks >= 10:
                stages = [
                    next((i for i, point in enumerate(raw_candidates) if re.search(pattern, point, re.I)), None)
                    for _, pattern in EXAMPLE_STAGES
                ]
                if all(index is not None for index in stages) and sorted(set(stages)) == stages:
                    first_stage, middle_stage, last_stage = stages
                    priority = (
                        raw_candidates[:3]
                        + [point for point in raw_candidates[3:first_stage] if EXAMPLE_START.match(point)]
                        + [raw_candidates[first_stage]]
                        + raw_candidates[middle_stage:middle_stage + 3]
                        + raw_candidates[last_stage:last_stage + 1]
                        + raw_candidates[last_stage + 2:last_stage + 3]
                    )
                    ordered_candidates = list(dict.fromkeys(priority + raw_candidates))
        elif section_focused:
            topic = r"\b" + r"\s+".join(map(re.escape, q_keywords)) + r"\b"
            primary = next((point for point in raw_candidates if re.search(topic, point, re.I)), None)
            labelled = [
                point for point in raw_candidates
                if point != primary and re.match(r"^[A-Z][A-Za-z -]{2,42}:", point)
            ]
            rest = [point for point in raw_candidates if point != primary and point not in labelled]
            ordered_candidates = ([primary] if primary else []) + labelled + rest
        elif q_type == "define":
            # Score and rank candidates by matching question keywords
            def def_score(cand: str) -> int:
                c_low = cand.lower()
                kw_score = sum(2 for k in q_keywords if re.search(r'\b' + re.escape(k) + r'\b', c_low))
                verb_score = 1 if any(w in c_low for w in ["is a", "is defined as", "refers to", "scheme that", "capability of"]) else 0
                return kw_score + verb_score

            def_candidates = [c for c in raw_candidates if def_score(c) > 0]
            def_candidates.sort(key=def_score, reverse=True)
            other_candidates = [c for c in raw_candidates if c not in def_candidates]
            ordered_candidates = def_candidates + other_candidates
        elif q_type == "compare":
            # Prioritize comparative statements
            comp_candidates = [
                c for c in raw_candidates 
                if any(w in c.lower() for w in ["whereas", "while", "unlike", "differs", "contrast", "instead of", "compared to"])
            ]
            other_candidates = [c for c in raw_candidates if c not in comp_candidates]
            ordered_candidates = comp_candidates + other_candidates
        elif q_type == "list":
            ordered_candidates = sorted(raw_candidates, key=lambda x: len(x))
        else:
            # Prefer statements that actually mention the asked subject. Retrieved
            # chunks can contain adjacent topics, so do not fill the answer with
            # unrelated fallback sentences.
            ordered_candidates = sorted(
                raw_candidates,
                key=lambda cand: sum(bool(re.search(r"\b" + re.escape(k) + r"\b", cand.lower())) for k in q_keywords),
                reverse=True,
            )

        # 4. Deduplicate and clean
        final_points = []
        seen = set()
        selected_terms = []
        words_used = 0
        first_eligible = None
        for c in ordered_candidates:
            clean = c.strip().rstrip(".")
            if not section_focused and topic_keywords and not any(
                re.search(r"\b" + re.escape(k) + r"\w*\b", clean.lower())
                or (k.endswith("ing") and re.search(r"\b" + re.escape(k[:-3] + "e") + r"\b", clean.lower()))
                for k in topic_keywords
            ):
                continue
            # When a source labels the same concept in a heading, avoid
            # repeating it just because the explanation is phrased differently.
            label = clean.split(":", 1)[0]
            norm = re.sub(r'[^a-zA-Z0-9]', '', label.lower())
            if len(clean) <= 18 or norm in seen:
                continue
            words = re.findall(r"\b[\w’-]+\b", clean.lower())
            if first_eligible is None:
                first_eligible = clean
            if words_used + len(words) > word_budget:
                continue
            terms = set(words) - STOP_WORDS
            qualifiers = {word for word in words if any(char.isdigit() for char in word) or word in {"not", "no", "never", "without"}}
            if any(
                qualifiers == previous_qualifiers
                and len(terms & previous_terms) >= 0.72 * len(terms | previous_terms)
                for previous_terms, previous_qualifiers in selected_terms
            ):
                continue
            seen.add(norm)
            selected_terms.append((terms, qualifiers))
            final_points.append(clean)
            words_used += len(words)
            if words_used >= word_budget:
                break

        if ordered_subsection:
            positions = {candidate.rstrip("."): index for index, candidate in enumerate(raw_candidates)}
            final_points.sort(key=positions.__getitem__)
        return final_points or ([first_eligible] if first_eligible else [])

    def _generate_with_synthesis_engine(self, question: str, marks: int, context_chunks: List[Dict[str, Any]],
                                       diagram_needed: bool, *, section_focused: bool = False,
                                       ordered_subsection: bool = False) -> Dict[str, Any]:
        """
        Academic synthesis engine that formulates structured answers strictly from document context
        without inventing statements, generic fillers, or unsupported diagrams.
        """
        combined_text = "\n\n".join(RUNNING_HEADER.sub("", chunk["text"]) for chunk in context_chunks)
        if ordered_subsection:
            combined_text = _subsection_prose(context_chunks)
        elif section_focused:
            combined_text = re.sub(
                r"(?m)^[ \t]*([A-Z][A-Za-z -]{2,42})\.[ \t]+(?=[A-Z])",
                "\u2029" + r"\1: ", combined_text,
            )
            combined_text = re.sub(
                r"(?<=[.!?])[ \t]+((?!(?:A|An|The|It|This|That|We|They)\b)"
                r"[A-Z][a-z]*(?: [a-z]+){0,2}(?:ness|tion|sion|ity|ment|ance|ence|ing))\.[ \t]+(?=[A-Z])",
                "\u2029" + r"\1: ", combined_text,
            )
        
        # Extract keywords from question to check relevance
        GENERIC_ACADEMIC_TERMS = {
            'algorithm', 'system', 'process', 'approach', 'method', 'concept',
            'structure', 'scheme', 'technique', 'types', 'type', 'functions',
            'function', 'memory', 'management',
            'hardware', 'storage', 'data', 'working', 'mechanism'
        }
        q_tokens = set(re.findall(r'\b[a-zA-Z]{3,}\b', question.lower())) - STOP_WORDS
        if diagram_needed:
            q_tokens -= {
                "draw", "sketch", "show", "include", "provide", "create", "generate",
                "label", "labeled", "labelled", "visualize", "visualise", "flowchart",
                "schematic", "graph", "chart", "plot",
            }
        text_lower = combined_text.lower()
        
        # Word boundary matching for precision
        matching_keywords = [k for k in q_tokens if re.search(r'\b' + re.escape(k) + r'\b', text_lower)]
        non_generic_tokens = q_tokens - GENERIC_ACADEMIC_TERMS

        # Require that specific, non-generic subject keywords are present in context
        if non_generic_tokens:
            matching_specific = [k for k in non_generic_tokens if re.search(r'\b' + re.escape(k) + r'\b', text_lower)]
            is_relevant_context = (len(matching_specific) / len(non_generic_tokens)) >= 0.50
        else:
            is_relevant_context = len(matching_keywords) > 0
        
        # Split sentences from context
        # Treat explicit PDF bullet markers as natural item boundaries. Keep
        # sentence boundaries intact and preserve newlines between chunks.
        sentences = [
            s.strip() for s in re.split(
                r'(?<=[.?!])\s+|\u2029|(?=[•\uf0b7\uf0a7▪◦])|(?<=\n)-\s+|(?<=[.:]\s)-\s+',
                combined_text
            ) if len(s.strip()) > 15
        ]
        
        # Filter relevant sentences containing question keywords
        relevant_sentences = []
        for s in sentences:
            s_lower = s.lower()
            if (
                any(re.search(r"\b" + re.escape(k) + r"\b", s_lower) for k in matching_keywords)
                and not (
                    "features" in q_tokens
                    and re.search(r"\b(?:disadvantages?|complexity|overhead)\b", s_lower)
                    and not re.search(r"\b(?:disadvantages?|complexity|overhead)\b", question.lower())
                )
                and not (
                    re.search(r"\bno\s*sql\b", s_lower)
                    and not re.search(r"\bno\s*sql\b", question.lower())
                    and not re.search(r"\btypes?\b", question.lower())
                )
            ):
                relevant_sentences.append(s)

        # Never fill a marks quota from arbitrary sentences in retrieved chunks.
        # If no retrieved sentence matches the question, the answer should be
        # reported as insufficient instead of mixing in adjacent topics.
        usable_sentences = relevant_sentences

        # A modifier such as "address" can match a DBMS table column while the
        # requested subject is paging. When a subject and domain modifier both
        # occur in retrieved text, require them to co-occur in each candidate
        # sentence before calling the context sufficient.
        broad_terms = GENERIC_ACADEMIC_TERMS | {'difference', 'differences', 'compare', 'between', 'advantages', 'disadvantages'}
        topic_terms = [k for k in q_tokens if k not in broad_terms]
        domain_terms = {'memory', 'management', 'address', 'translation', 'hardware', 'storage'}
        available_domain_terms = [
            k for k in q_tokens & domain_terms
            if re.search(r'\b' + re.escape(k) + r'\b', text_lower)
        ]
        if topic_terms and available_domain_terms:
            def has_topic(sentence: str) -> bool:
                s = sentence.lower()
                return any(
                    re.search(r'\b' + re.escape(k) + r'\w*\b', s)
                    or (k.endswith('ing') and re.search(r'\b' + re.escape(k[:-3] + 'e') + r'\b', s))
                    for k in topic_terms
                )
            usable_sentences = [
                s for s in usable_sentences
                if has_topic(s) and any(re.search(r'\b' + re.escape(k) + r'\b', s.lower()) for k in available_domain_terms)
            ]

        if section_focused:
            is_relevant_context = True
            usable_sentences = sentences

        # If insufficient topical coverage or no usable academic text, state insufficient information
        if not is_relevant_context or not usable_sentences:
            return {
                "question": question,
                "marks": marks,
                "scheme": {
                    "target_marks": marks,
                    "components": [
                        {"component": "Relevance & Content Verification", "marks": marks}
                    ],
                    "total_allocated": marks
                },
                "answer_markdown": NOT_ENOUGH_INFO_MSG,
                "word_budget": answer_word_budget(marks),
                "generated_points_count": 0,
                "structured_output": {
                    "schema_version": "2.0",
                    "topic": question,
                    "content_type": "conceptual_definition",
                    "domain": "Academic Repository",
                    "executive_summary": NOT_ENOUGH_INFO_MSG,
                    "key_entities": [],
                    "sections": [],
                    "technical_attributes": {},
                    "missing_or_uncertain_fields": ["All required content is absent from the selected document."],
                    "examiner_takeaways": ["Verify that your question is covered in the active document."]
                },
                "is_structured": False,
                "tips_for_full_marks": [
                    "Ensure the question is directly covered in the uploaded course materials."
                ],
                "sources": context_chunks,
                "has_sufficient_context": False
            }

        numbered_points = self._extract_grounded_points(
            question, marks, usable_sentences, context_chunks, section_focused=section_focused,
            ordered_subsection=ordered_subsection,
        )
        generated_count = len(numbered_points)
        word_budget = answer_word_budget(marks)

        # Execute Structured Output Pipeline: Content Analysis -> Schema Selection -> Transformation
        analysis = StructuredOutputPipeline.analyze_content(question, context_chunks)
        analysis["sentences"] = numbered_points
        structured_data = StructuredOutputPipeline.generate_structured_data(
            question=question,
            marks=marks,
            context_chunks=context_chunks,
            analysis=analysis,
        )

        # Validate generated structure
        is_valid, validation_errors = StructuredOutputPipeline.validate_structured_output(structured_data)
        if not is_valid:
            print(f"Structured output validation errors: {validation_errors}")

        structured_data["word_budget"] = word_budget
        structured_data["generated_points"] = generated_count

        # Build answer_markdown in required format
        raw_answer = "\n".join(f"{i}. {pt}." for i, pt in enumerate(numbered_points, 1))
        exam_format = ordered_subsection or (
            marks >= 5 and re.match(r"^\s*(?:explain|describe|discuss)\b", question, re.I)
        )
        full_answer = (
            _format_exam_answer(
                numbered_points, question, marks,
                combined_text if ordered_subsection else " ".join(numbered_points),
            ) if exam_format
            else _format_answer_markdown(raw_answer, question, marks, generated_count)
        )

        # Determine official mark components
        if marks == 2:
            components = [
                {"component": "Formal Definition / Core Technical Concept", "marks": 1.0},
                {"component": "Key Characteristic / Operational Principle", "marks": 1.0}
            ]
        elif marks == 5:
            components = [
                {"component": "Introduction & Formal Definition", "marks": 1.0},
                {"component": "Working Mechanism & Core Operational Points", "marks": 2.5},
                {"component": "Technical Details & Context", "marks": 1.5}
            ]
        elif marks == 10:
            components = [
                {"component": "Conceptual Introduction & Theoretical Background", "marks": 1.5},
                {"component": "Neat Labeled Architecture / Flow Diagram", "marks": 3.0},
                {"component": "Detailed Technical Breakdown & Step-by-Step Working", "marks": 3.5},
                {"component": "Operational Rules & System Analysis", "marks": 2.0}
            ]
        else: # 15 marks
            components = [
                {"component": "In-depth Theoretical Foundation & System Principles", "marks": 2.0},
                {"component": "Exhaustive System Architecture & Labeled Diagram", "marks": 4.0},
                {"component": "Detailed Multi-Stage Component & Protocol Analysis", "marks": 5.0},
                {"component": "Operational Workflow & Technical Details", "marks": 2.5},
                {"component": "Comparative Analysis, Trade-offs & Concluding Remarks", "marks": 1.5}
            ]

        components = calibrate_scheme_components(components, marks)

        return {
            "question": question,
            "marks": marks,
            "scheme": {
                "target_marks": marks,
                "components": components,
                "total_allocated": marks
            },
            "structured_output": structured_data,
            "is_structured": True,
            "answer_markdown": full_answer,
            "word_budget": word_budget,
            "generated_points_count": generated_count,
            "tips_for_full_marks": [
                f"Structure your response strictly following the {marks}-mark rubric.",
                "Highlight key terminology in bold during written examinations.",
                f"Examiners allot {components[1]['marks'] if len(components) > 1 else 1} marks specifically for neat schematics where applicable."
            ],
            "sources": context_chunks,
            "has_sufficient_context": True
        }
