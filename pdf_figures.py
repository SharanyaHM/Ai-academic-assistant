"""Locate and render existing figures in active uploaded PDFs."""

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re

import pymupdf


FIGURE = re.compile(
    r"\b(?:fig(?:ure)?\.?\s*|(?:flow\s*chart|(?:block |architecture )?diagram|chart|illustration|graph)\s+)"
    r"(\d+(?:[.\-]\d+)*[a-z]?)\b",
    re.I,
)
CAPTION = re.compile(r"^\s*" + FIGURE.pattern + r"\s*[:.\-–—)]?\s*(.*)$", re.I)
REFERENCE_DESCRIPTION = re.compile(
    r"^(?:shows?|depicts?|illustrates?|presents?|describes?|compares?|represents?|demonstrates?)\b",
    re.I,
)
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n[ \t]*\n")
SUBSECTION = re.compile(
    r"\b\d+(?:\.\d+){2,}[ \t\u2002\u2003]+([A-Z][^\n.!?]{2,79})(?=\n|$)"
)
VISUAL_HEADING = re.compile(
    r"\b(?:flow\s*chart|block diagram|architecture diagram|schematic|graph|(?:system|software) architecture"
    r"|(?:data|process|control) flow diagram|diagram)\b",
    re.I,
)
OTHER_CAPTION = re.compile(r"\b(?:table|photo(?:graph)?|screenshot|portrait)\b", re.I)
STOP_WORDS = set(
    ("about answer are architecture based block can chart compare could describe diagram display draw "
     "example explain figure find flowchart from give graph illustrate include labeled labelled "
     "labels make model neat original page please provide representation retrieve schematic "
     "show shown sketch the their this using visual visualize what which with would").split()
)


@dataclass(frozen=True)
class Figure:
    source: str
    page: int
    number: str | None
    kind: str
    explanation: str
    image: bytes
    full_page: bool


@dataclass(frozen=True)
class FigureReference:
    label: str
    number: str
    caption: str | None
    associated_text: str
    relevance: str
    doc_id: str
    source: str
    page: int | None
    topic_overlap: int


def _terms(text: str) -> set[str]:
    words = set(re.findall(r"[a-z][a-z0-9]{2,}", text.casefold())) - STOP_WORDS
    return {word[:-1] if len(word) > 4 and word.endswith("s") else word for word in words}


def figure_numbers(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(match[1].casefold() for match in FIGURE.finditer(text)))


def _reference_key(match):
    prefix = match.string[match.start():match.start(1)].casefold().replace(" ", "").rstrip(".\n\t")
    return "figure" if prefix == "fig" else prefix, match[1].casefold()


def _reference_caption(passage, match):
    """Read a caption-like heading or a description stated explicitly in prose."""
    line_start = passage.rfind("\n", 0, match.start()) + 1
    tail = passage[match.end():]
    first_line = tail.split("\n", 1)[0].strip()
    if REFERENCE_DESCRIPTION.match(first_line):
        return SENTENCE_BREAK.split(tail.strip(), maxsplit=1)[0]
    if passage[line_start:match.start()].strip():
        return None
    if first_line:
        if re.match(r"^[:–—-]", first_line):
            return first_line[1:].strip() or None
        if not re.match(r"^[.,;)\]]|^(?:is|was|can|will|has|and|or)\b", first_line, re.I):
            return first_line
        return None
    # PDF extraction can put the number and each caption line on separate lines.
    lines = tail.splitlines()[1:4]
    caption = []
    for line in lines:
        line = line.strip()
        if not line or len(line) > 100 or FIGURE.search(line):
            break
        if caption and (caption[-1].endswith((".", "!", "?")) or not line[0].islower()):
            break
        caption.append(line)
    return " ".join(caption) or None


def extract_figure_references(question, retrieved_chunks, active_doc_ids) -> list[FigureReference]:
    """Collect explicit references with verbatim evidence, ranked by question relevance."""
    topic = _terms(FIGURE.sub("", question))
    requested = {_reference_key(match) for match in FIGURE.finditer(question)}
    active_ids = set(active_doc_ids)
    ranked = {}
    captions = {}
    for index, chunk in enumerate(retrieved_chunks):
        doc_id = chunk.get("doc_id")
        if doc_id not in active_ids:
            continue
        passage = chunk.get("text", "")
        if not FIGURE.search(passage):
            continue
        chunk_overlap = len(topic & _terms(passage))
        # Mask punctuation inside reference labels so "Fig." stays in its sentence.
        masked = FIGURE.sub(lambda match: "x" * len(match[0]), passage)
        start = 0
        sentence_ends = [(boundary.start(), boundary.end()) for boundary in SENTENCE_BREAK.finditer(masked)]
        sentence_ends.append((len(passage), len(passage)))
        for end, next_start in sentence_ends:
            associated = passage[start:end].strip()
            associated_terms = _terms(associated)
            for match in FIGURE.finditer(passage, start, end):
                reference_key = _reference_key(match)
                key = (doc_id, reference_key)
                caption = _reference_caption(passage, match)
                overlap = len(topic & (associated_terms | _terms(caption or "")))
                score = (reference_key in requested, overlap, chunk_overlap, -index)
                if caption:
                    caption_score = (not REFERENCE_DESCRIPTION.match(caption), score)
                    if key not in captions or caption_score > captions[key][0]:
                        captions[key] = (caption_score, caption)
                if key not in ranked or score > ranked[key][0]:
                    ranked[key] = (score, match[0], associated, chunk)
            start = next_start

    references = []
    for key, (score, label, associated, chunk) in sorted(
        ranked.items(), key=lambda item: item[1][0], reverse=True
    ):
        doc_id, (_, number) = key
        explicit, overlap, chunk_overlap, _ = score
        if explicit:
            relevance = "The question names this reference."
        elif overlap:
            relevance = "The associated text or caption shares topic terms with the question."
        elif chunk_overlap:
            relevance = "The retrieved passage shares topic terms with the question."
        else:
            relevance = "The retrieved passage mentions this figure. The match to the question is unclear."
        references.append(FigureReference(
            label, number, captions[key][1] if key in captions else None, associated, relevance,
            doc_id, chunk.get("source_doc", "Document"), chunk.get("page"), overlap or chunk_overlap,
        ))
    return references


def _matching_pdf_subsections(question, document_chunks, active_doc_ids):
    """Yield contiguous text for numbered subsections matching the question."""
    def title_words(text):
        return [
            word for word in re.findall(r"[a-z]{2,}", text.casefold())
            if word not in STOP_WORDS and word not in {"an", "of", "in", "to"}
        ]

    query = title_words(question)
    if len(query) < 3:
        return
    documents = defaultdict(list)
    for chunk in document_chunks:
        if chunk.get("doc_id") in active_doc_ids and isinstance(chunk.get("chunk_id"), int):
            documents[chunk["doc_id"]].append(chunk)

    matches = []
    for doc_id, chunks in documents.items():
        chunks.sort(key=lambda chunk: chunk["chunk_id"])
        for index, chunk in enumerate(chunks):
            for heading in SUBSECTION.finditer(chunk["text"]):
                title = title_words(heading[1])
                size = len(title)
                if size < 3 or not size <= len(query) <= size + 2:
                    continue
                for offset in range(len(query) - size + 1):
                    differences = [
                        (left, right) for left, right in zip(title, query[offset:offset + size])
                        if left != right
                    ]
                    if not differences or (
                        len(differences) == 1 and SequenceMatcher(None, *differences[0]).ratio() >= 0.75
                    ):
                        matches.append(((size, -len(differences)), doc_id, index, heading.end()))
                        break

    for _, doc_id, index, start in sorted(matches, key=lambda match: match[0], reverse=True):
        section = []
        for chunk in documents[doc_id][index:index + 12]:
            text = chunk["text"][start:]
            start = 0
            boundary = SUBSECTION.search(text)
            body = (text[:boundary.start()] if boundary else text).strip()
            if body:
                section.append({**chunk, "text": body})
            if boundary:
                break
        if section:
            yield section


def find_matching_pdf_subsection(question, document_chunks, active_doc_ids):
    return next(_matching_pdf_subsections(question, document_chunks, active_doc_ids), [])


def find_section_figure_references(question, document_chunks, active_doc_ids):
    """Find explicit references in the PDF subsection named in the question."""
    if FIGURE.search(question):
        return []
    for section in _matching_pdf_subsections(question, document_chunks, active_doc_ids):
        references = extract_figure_references(question, section, {section[0]["doc_id"]})
        if references:
            return references
    return []


def _figure_type(text: str) -> str:
    if re.search(r"\bflow\s*chart\b", text, re.I):
        return "Flowchart"
    if re.search(r"\bblock diagram\b", text, re.I):
        return "Block Diagram"
    if re.search(r"\barchitecture\b", text, re.I):
        return "Architecture Diagram"
    return "Other"


def _anchors(lines):
    for index, (text, box) in enumerate(lines):
        if not text or len(text) > 210:
            continue
        match = CAPTION.match(text)
        if match:
            description = match[2].strip()
            caption_box = box
            if not description and index + 1 < len(lines) and box is not None:
                following, following_box = lines[index + 1]
                if following_box is not None:
                    same_line = (
                        box.y0 < following_box.y1 and following_box.y0 < box.y1
                        and 0 <= following_box.x0 - box.x1 <= 40
                    )
                    next_line = (
                        0 <= following_box.y0 - box.y1 <= 12
                        and abs(following_box.x0 - box.x0) <= 20
                    )
                    if same_line or next_line:
                        description = following
                        caption_box = box | following_box
                        if next_line and not same_line:
                            previous_box = following_box
                            for extra, extra_box in lines[index + 2:index + 4]:
                                if (
                                    extra_box is None
                                    or not -4 <= extra_box.y0 - previous_box.y1 <= 6
                                    or abs(extra_box.x0 - following_box.x0) > 8
                                    or extra_box.width > 115
                                    or CAPTION.match(extra)
                                ):
                                    break
                                description += f" {extra}"
                                caption_box |= extra_box
                                previous_box = extra_box
            if not OTHER_CAPTION.match(description):
                yield index, match[1], description, caption_box
        elif len(text) <= 120 and VISUAL_HEADING.search(text) and not text.endswith((".", "?", "!")):
            yield index, None, text, box


def _native_lines(page):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("dict", flags=flags, sort=True)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                yield text, pymupdf.Rect(line["bbox"])


def _near_caption(box, visual):
    overlap = max(0, min(box.x1, visual.x1) - max(box.x0, visual.x0))
    if overlap < min(box.width, visual.width) * 0.25:
        return None
    distance = max(0, box.y0 - visual.y1, visual.y0 - box.y1)
    return distance if distance <= 80 else None


def _page_candidates(page, indexed_text, topic, requested, rank):
    bounds = page.rect * page.derotation_matrix
    images = [pymupdf.Rect(info["bbox"]) & bounds for info in page.get_image_info()]
    images = [box for box in images if box.width >= 65 and box.height >= 40]
    scanned_page = any(box.get_area() >= bounds.get_area() * 0.68 for box in images)
    native = list(_native_lines(page))
    drawings = page.get_drawings()
    clusters = page.cluster_drawings(drawings=drawings, x_tolerance=9, y_tolerance=9) if drawings else []
    vectors = [box for box in clusters if box.width >= 65 and box.height >= 35 and not box.is_empty]
    lines = native
    if scanned_page and len(" ".join(text for text, _ in native)) < 40:
        lines = [(text.strip(), None) for text in indexed_text.splitlines() if text.strip()]

    anchors = list(_anchors(lines))
    for index, number, caption, caption_box in anchors:
        label = FIGURE.search(lines[index][0]) if number else None
        exact_number = bool(requested and label and _reference_key(label) == requested)
        if requested and not exact_number:
            continue
        caption_matches = topic & _terms(caption)
        nearby = " ".join(text for text, _ in lines[max(0, index - 3):index + 4])
        nearby_matches = topic & _terms(nearby)
        minimum = min(2, len(topic))
        if not exact_number and (
            not minimum or (len(caption_matches) < minimum and (
                not caption_matches or len(nearby_matches) < minimum
            ))
        ):
            continue

        clip = None
        if caption_box is not None:
            nearby_images = [
                (distance, box) for box in images
                if (distance := _near_caption(caption_box, box)) is not None
            ]
            nearby_vectors = [
                box for box in vectors if _near_caption(caption_box, box) is not None
            ]
            if not nearby_images and not nearby_vectors:
                continue
            if not scanned_page:
                image_boxes = [box for _, box in nearby_images]
                visual = None
                if len(nearby_vectors) == 1 and all(
                    nearby_vectors[0].intersects(box) for box in image_boxes
                ):
                    visual = nearby_vectors[0] | caption_box
                    for box in images:
                        if nearby_vectors[0].intersects(box):
                            visual |= box
                elif len(image_boxes) == 1 and not nearby_vectors:
                    visual = image_boxes[0] | caption_box
                if visual is not None:
                    # A crop is safe only when it isolates one caption and keeps nearby labels.
                    label_zone = pymupdf.Rect(
                        visual.x0 - 14, visual.y0 - 14, visual.x1 + 14, visual.y1 + 14
                    )
                    other_caption = any(
                        other_index != index and other_box is not None and visual.intersects(other_box)
                        for other_index, other_number, _, other_box in anchors if other_number
                    )
                    external_text = any(
                        line_box.intersects(label_zone) and not visual.contains(line_box)
                        for _, line_box in native
                    )
                    if not other_caption and not external_text:
                        clip = pymupdf.Rect(
                            visual.x0 - 6, visual.y0 - 6, visual.x1 + 6, visual.y1 + 6
                        ) & bounds
        elif not scanned_page:
            continue

        # Captions and figure references take precedence over nearby body text.
        score = 100 * exact_number + 3 * bool(number) + 12 * len(caption_matches) + 2 * len(nearby_matches) + rank
        explanation = f"The PDF labels this visual “{caption}”." if caption else "This visual is identified by its figure number in the PDF."
        if caption_matches:
            explanation += " The label matches the topic in the question."
        yield score, number, _figure_type(caption), explanation, clip

    if topic and rank and not requested:
        for box in vectors:
            labels = page.get_textbox(box).splitlines()
            matches = topic & _terms(" ".join(labels))
            if len(labels) >= 2 and len(matches) >= min(2, len(topic)):
                yield (
                    3 * len(matches) + rank, None, "Other",
                    "Text labels inside this visual match the topic in the question.", None,
                )


def find_pdf_figure(question, documents, active_doc_ids, retrieved_chunks, *, reference_label="") -> Figure | None:
    """Return the best evidenced figure and a faithful image from its source page."""
    topic = _terms(question) - {"fig"}
    reference = FIGURE.search(reference_label or question)
    requested = _reference_key(reference) if reference else None
    ranks = defaultdict(int)
    for index, chunk in enumerate(retrieved_chunks):
        key = (chunk.get("doc_id"), chunk.get("page"))
        ranks[key] = max(ranks[key], max(1, 4 - index))

    best = None
    for document in documents:
        doc_id = document.get("doc_id")
        path = Path(document["file_path"])
        if doc_id not in active_doc_ids or path.suffix.lower() != ".pdf":
            continue
        with pymupdf.open(path) as pdf:
            for indexed in document.get("pages", []):
                page_num = indexed["page_number"]
                text = indexed["text"]
                rank = ranks[(doc_id, page_num)]
                if requested:
                    if not any(_reference_key(match) == requested for match in FIGURE.finditer(text)):
                        continue
                elif not topic.intersection(_terms(text)) or not (rank or FIGURE.search(text) or VISUAL_HEADING.search(text)):
                    continue
                page = pdf[page_num - 1]
                for score, number, kind, explanation, clip in _page_candidates(page, text, topic, requested, rank):
                    if best and score <= best[0]:
                        continue
                    region = page.rect if clip is None else clip * page.rotation_matrix
                    if region.is_empty:
                        continue
                    dpi = max(1, min(175, int(2400 * 72 / max(region.width, region.height))))
                    image = page.get_pixmap(clip=region, dpi=dpi, annots=False).tobytes("png")
                    source = document.get("original_filename") or document.get("source_doc", path.name)
                    best = (score, Figure(source, page_num, number, kind, explanation, image, clip is None))
    return best[1] if best else None


def select_figure_reference(question, references, *, wants_diagram, answer_text=""):
    """Prefer an explicit request, then an answer citation verified in the PDF passages."""
    requested = FIGURE.search(question)
    if requested:
        return next((
            reference for reference in references
            if _reference_key(FIGURE.search(reference.label)) == _reference_key(requested)
        ), None)
    cited = {_reference_key(match) for match in FIGURE.finditer(answer_text)}
    for reference in references:
        if _reference_key(FIGURE.search(reference.label)) in cited:
            return reference
    if references:
        top = references[0]
        if wants_diagram or top.topic_overlap:
            return top
    return None
