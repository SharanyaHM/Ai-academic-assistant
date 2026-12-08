"""Text extraction and question numbering for uploaded evaluation documents."""

import re


def question_key(number: str) -> str:
    """Treat Q1(a), 1(a), and 1a as the same question identifier."""
    key = re.sub(r"^(?:question|answer|ans|q)\.?(?:\s*no\.?)?(?=\s*\d)", "", number.strip(), flags=re.I)
    key = re.sub(r"\s+", "", key.casefold()).rstrip(".:")
    return re.sub(
        r"^(\d+(?:\.\d+)*)(?:[.-]([a-z])\)?|\(([a-z])\))$",
        lambda match: match[1] + (match[2] or match[3]), key,
    )


def extract_marking_table(files) -> list[dict]:
    """Read rows separated into question-number, solution, and marks columns."""
    import pymupdf

    rows = []
    for file in files:
        content = file.getvalue()
        if b"%PDF-" not in content[:1024]:
            continue
        with pymupdf.open(stream=content, filetype="pdf") as document:
            for page in document:
                bounds = page.rect
                words = page.get_text("words")
                left_column = sorted(
                    (word for word in words if word[0] < bounds.width * 0.11),
                    key=lambda word: (word[1], word[0]),
                )
                anchors = []
                for index, word in enumerate(left_column):
                    label = word[4]
                    if re.fullmatch(r"\d{1,3}[.)]?", label) and index + 1 < len(left_column):
                        following = left_column[index + 1]
                        if abs(word[1] - following[1]) < 4 and re.fullmatch(r"[a-z]\.?\)", following[4], re.I):
                            label = f"{label.rstrip('.)')}.{following[4].replace('.', '')}"
                    if re.fullmatch(r"\d{1,3}\s*\.\s*[a-z]\s*\)", label, re.I):
                        question_starts = [
                            item[1] for item in words if bounds.width * 0.105 < item[0] < bounds.width * 0.16
                            and abs(item[1] - word[1]) <= 34 and re.fullmatch(
                                r"define|identify|illustrate|explain|apply|distinguish|with|definition",
                                item[4], re.I,
                            )
                        ]
                        start = min(question_starts, key=lambda y: abs(y - word[1]), default=word[1])
                        anchors.append((start, word[1], word[2], question_key(label)))
                for index, (top, label_top, label_right, number) in enumerate(anchors):
                    # Scanned forms can be tilted, with the question and marks above the label.
                    next_top = anchors[index + 1][0] - 2 if index + 1 < len(anchors) else bounds.height * 0.95
                    edge = bounds.width * 0.945
                    clip = pymupdf.Rect(max(label_right + 1, bounds.width * 0.105), top - 2, edge, next_top)
                    body = page.get_text("text", clip=clip).strip()
                    marks = [
                        (abs(word[1] - top), word[4]) for word in words
                        if word[0] >= bounds.width * 0.87 and abs(word[1] - top) <= 28
                        and re.fullmatch(r"[1-9]\d?(?:\.\d+)?", word[4])
                    ]
                    if body:
                        total = min(marks)[1] if marks else ""
                        if not total:
                            margin = pymupdf.Rect(bounds.width * 0.88, max(top - 20, 0),
                                                  bounds.width * 0.99, min(label_top + 38, next_top))
                            recognized = _read_marking_crop(page, margin)
                            numbers = re.findall(r"(?m)^\s*([1-9]\d?)\s*$", recognized)
                            if len(numbers) == 1:
                                total = numbers[0]
                        image_text = ""
                        if len(body.split()) <= 75 and page.get_image_info():
                            image_text = _read_marking_crop(page, clip)
                        rows.append({
                            "number": number, "text": body, "total": total,
                            "image_text": image_text, "source_page": page.number + 1,
                        })
    return rows


def _read_marking_crop(page, rect) -> str:
    """Use OCR for text inside table images or handwritten marks where available."""
    import pymupdf

    try:
        pixmap = page.get_pixmap(clip=rect, dpi=220)
        with pymupdf.open(stream=pixmap.pdfocr_tobytes(language="eng"), filetype="pdf") as crop:
            return crop[0].get_text().strip()
    except (RuntimeError, ValueError, OSError):
        return ""


def extract_evaluation_text(content: bytes) -> str:
    """Read a PDF or image, using English Tesseract OCR where needed."""
    import pymupdf

    if not content or len(content) > 20 * 1024**2:
        raise ValueError("Each file must contain data and be no larger than 20 MB.")
    if b"%PDF-" in content[:1024]:
        pdf_bytes = content
    else:
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            image_type = "png"
        elif content.startswith(b"\xff\xd8\xff"):
            image_type = "jpeg"
        else:
            raise ValueError("Upload a valid PDF, PNG, or JPEG.")
        with pymupdf.open(stream=content, filetype=image_type) as image:
            if max(image[0].rect.width, image[0].rect.height) > 8000:
                raise ValueError("Resize the photo before running OCR.")
            pdf_bytes = image.convert_to_pdf()

    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("Unlock the PDF before uploading it.")
        for page in document:
            text = page.get_text("text", sort=True).strip()
            if len(text) < 15 and page.get_image_info():
                longest_side = max(page.rect.width, page.rect.height)
                dpi = min(240, max(1, int(3000 * 72 / longest_side)))
                try:
                    text_page = page.get_textpage_ocr(language="eng", dpi=dpi, full=True)
                except (RuntimeError, ValueError, OSError) as error:
                    raise ValueError(
                        f"OCR failed on page {page.number + 1}. Check the scan and your Tesseract English language data."
                    ) from error
                ocr_text = page.get_text("text", textpage=text_page, sort=True).strip()
                if len(ocr_text) > len(text):
                    text = ocr_text
            if text:
                pages.append(text)
    return "\n\n".join(pages)


def read_evaluation_files(files) -> str:
    """Read uploaded pages in the order they were supplied."""
    texts = []
    for file in files:
        try:
            text = extract_evaluation_text(file.getvalue())
        except (ImportError, RuntimeError, OSError, ValueError) as error:
            raise ValueError(f"{file.name}: {error}") from error
        if not text:
            raise ValueError(f"{file.name}: no readable text found. Try a clearer scan or a PDF with selectable text.")
        texts.append(text)
    return "\n\n".join(texts)
