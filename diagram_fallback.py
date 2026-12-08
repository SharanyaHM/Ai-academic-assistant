"""Extract explicitly stated diagram relationships from a PDF passage."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class DiagramSpec:
    labels: list[str]
    edges: list[tuple[int, int, str, bool]]
    decision: bool = False


_STOP_WORDS = set(
    ("about algorithm an and architecture as based block chart components create describe diagram "
     "does draw explain figure flow flowchart for from generate give how illustrate in include is "
     "label labelled labeled make model neat of on or pdf please plot process provide question "
     "representation show sketch step steps system the to using visual visualize what with workflow works").split()
)
_CONDITIONAL = re.compile(
    r"\b(?:if|unless|otherwise|else|goto|go to|return to|repeat until|loop back)\b", re.I
)
_NODE = r"[A-Za-z0-9][^.!?;:\n]{0,110}"


def _terms(text: str) -> set[str]:
    return set(re.findall(r"\b[a-z][a-z0-9]+\b", text.lower())) - _STOP_WORDS


def _relationship_phrases(passage: str):
    for phrase in re.split(r"(?<=[.!?])\s+|[\r\n]+", passage):
        phrase = phrase.strip().rstrip(".!?")
        if phrase:
            yield phrase


def _components(list_text: str) -> list[str]:
    if "," in list_text:
        pieces = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+(?=(?:a|an|the)\s)", list_text, flags=re.I)
    else:
        pieces = re.split(r"\s+and\s+(?=(?:a|an|the)\s)", list_text, flags=re.I)
    if any(
        not re.fullmatch(r"[\w][\w .()&/-]{0,65}", piece)
        or len(piece.split()) > 9
        or re.search(r"\b(?:which|who|that|because)\b", piece, re.I)
        for piece in pieces
    ):
        return []
    return pieces


def _block_diagrams(passage: str):
    for phrase in _relationship_phrases(passage):
        if re.search(r"\b(?:not|never|without|may|might|could|would|if|unless)\b", phrase, re.I):
            continue
        membership = re.fullmatch(
            rf"({_NODE}?)\s+(consists of|is composed of|is made up of|comprises|contains|includes)"
            r"\s*:?\s*(.{1,240})",
            phrase,
            re.I,
        )
        if membership:
            parent, action, members = membership.groups()
            components = _components(members)
            if 1 <= len(components) <= 5 and len({part.casefold() for part in components}) == len(components):
                yield DiagramSpec(
                    [parent, *components],
                    [(0, index, action, False) for index in range(1, len(components) + 1)],
                )

        transfer = re.fullmatch(
            rf"({_NODE}?)\s+((?:sends|forwards|passes|transmits|delivers)\s+[^.!?;:\n]{{1,55}}?)"
            rf"\s+to\s+({_NODE})",
            phrase,
            re.I,
        )
        if transfer:
            source, action, target = transfer.groups()
            yield DiagramSpec([source, target], [(0, 1, action, True)])

        connection = re.fullmatch(
            rf"({_NODE}?)\s+(connects to|is connected to|communicates with|interfaces with)\s+({_NODE})",
            phrase,
            re.I,
        )
        if connection:
            source, action, target = connection.groups()
            yield DiagramSpec([source, target], [(0, 1, action, False)])

        mapping = re.fullmatch(
            rf"({_NODE}?\s+maps)\s+([^.!?;:\n]{{1,80}}?)\s+(?:to|onto)\s+({_NODE})",
            phrase,
            re.I,
        )
        if mapping:
            action, source, target = mapping.groups()
            yield DiagramSpec([source, target], [(0, 1, action, True)])


def _linear(labels: list[str]) -> DiagramSpec:
    return DiagramSpec(labels, [(index, index + 1, "", True) for index in range(len(labels) - 1)])


def _flowcharts(passage: str):
    for branch in re.finditer(
        r"\bif\s+([^.!?,;\n]{3,100}?)(?:,\s*|\s+then\s+)"
        r"([^.!?;\n]{3,120}?)\s*[,.;\n]\s*(?:otherwise|else)\b[:,]?\s*([^.!?;\n]{3,120})",
        passage,
        re.I,
    ):
        condition, yes, no = (value.strip() for value in branch.groups())
        if not any(_CONDITIONAL.search(value) for value in (condition, yes, no)):
            yield DiagramSpec([condition, yes, no], [(0, 1, "Yes", True), (0, 2, "No", True)], decision=True)

    step = r"^[ \t]*(?:step[ \t]+)?(\d{1,2})[ \t]*[:.)-][ \t]*(\S[^\n]*)"
    groups = re.finditer(rf"(?im)(?:{step}(?:\n|$)){{2,}}", passage)
    for group in groups:
        heading = passage[:group.start()].rstrip().split("\n")[-1]
        if not (
            re.match(r"\s*step\b", group.group(), re.I)
            or re.search(r"\b(?:steps|procedure|workflow|algorithm|sequence)\b", heading, re.I)
        ):
            continue
        items = re.findall(rf"(?im){step}", group.group())
        numbers = [int(number) for number, _ in items]
        if (
            2 <= len(numbers) <= 12
            and all(right == left + 1 for left, right in zip(numbers, numbers[1:]))
            and not _CONDITIONAL.search(group.group())
        ):
            yield _linear([f"Step {number}: {text.strip()}" for number, text in items])

    for line in passage.splitlines():
        if _CONDITIONAL.search(line):
            continue
        labels = [part.strip() for part in re.split(r"\s*(?:→|->)\s*", line)]
        if 2 <= len(labels) <= 12 and all(0 < len(label) <= 120 for label in labels):
            yield _linear(labels)

    for paragraph in re.split(r"\n\s*\n", passage):
        phrases = list(_relationship_phrases(paragraph))
        markers = r"(?:first|next|then|afterward|afterwards|finally)\s*,"
        labels = [phrase for phrase in phrases if re.match(markers, phrase, re.I)]
        if (
            2 <= len(labels) <= 12 and re.match(r"first\s*,", labels[0], re.I)
            and len(labels) == len(phrases) and not _CONDITIONAL.search(paragraph)
            and all(len(label) <= 150 for label in labels)
        ):
            yield _linear(labels)


def extract_diagram(question: str, chunks: list[dict], kind: str):
    """Pick a diagram backed by one relevant passage and return its source."""
    topic = _terms(question)
    choices = {"block": _block_diagrams, "flowchart": _flowcharts}
    if not topic or kind not in choices:
        return None, None
    best = None
    best_score = (0, 0)
    for chunk in chunks:
        passage = chunk.get("text", "")
        if len(topic & _terms(passage)) < min(2, len(topic)):
            continue
        heading = passage.lstrip().partition("\n")[0].strip()
        heading_matches = topic & _terms(heading) if len(heading) <= 75 and not heading.endswith((".", "?", "!")) else set()
        for spec in choices[kind](passage):
            if any(not label.strip() or len(label) > 250 for label in spec.labels):
                continue
            evidence = " ".join(spec.labels + [action for _, _, action, _ in spec.edges])
            matches = topic & _terms(evidence)
            if not matches and heading_matches and spec.labels[0] in passage[:500]:
                matches = heading_matches
            if not matches:
                continue
            score = (len(matches), 1 if spec.decision else 0)
            if score > best_score:
                best_score = score
                best = (spec, chunk)
    return best or (None, None)
