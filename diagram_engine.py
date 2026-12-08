from html import escape
import re
from textwrap import wrap
from typing import Dict, Any, Optional, Tuple, List
from diagram_fallback import DiagramSpec, extract_diagram

class DiagramEngine:
    """
    Academic Diagram Engine.
    Generates verified Mermaid.js diagrams strictly grounded in retrieved PDF context.
    Eliminates generic/unrelated fallback diagrams and validates syntax before rendering.
    """

    @staticmethod
    def excludes_diagram(question: str) -> bool:
        return bool(re.search(
            r"\b(?:without|no|do not|don['’]t)\b[^.!?]*"
            r"\b(?:figure|diagram|flowchart|schematic|graph|chart)s?\b",
            question,
            re.I,
        ))

    @classmethod
    def should_include_diagram(cls, question: str, marks: int,
                               context_chunks: Optional[List[Dict[str, Any]]] = None,
                               forced: bool = False) -> bool:
        """Check whether the question asks for a visual explanation."""
        if context_chunks is not None and not context_chunks:
            return False
        visual = r"(?:diagram|flowchart|schematic|graph|chart)s?"
        if cls.excludes_diagram(question):
            return False
        return forced or bool(
            re.search(r"\b(?:draw|sketch|plot|visuali[sz]e)\b", question, re.I)
            or re.search(r"\b(?:fig(?:ure)?\.?)\s*\d+", question, re.I)
            or re.search(rf"\b{visual}\s*[?.!]*\s*$", question, re.I)
            or re.search(
                rf"\b(?:with|using|include|show|provide|create|generate|make|construct|give)\b"
                rf"[^.!?]*\b{visual}\b|\b{visual}\s+of\b", question, re.I
            )
        )

    @classmethod
    def sanitize_mermaid_code(cls, code: str) -> str:
        """Cleans and normalizes Mermaid.js code strings."""
        if not code:
            return ""

        # Remove markdown fences if model returned them
        code = re.sub(r"^```(?:mermaid)?", "", code, flags=re.MULTILINE)
        code = re.sub(r"```$", "", code, flags=re.MULTILINE).strip()

        # Fix unescaped parentheses inside node labels e.g., A[Process (P1)] -> A["Process (P1)"]
        code = re.sub(r'\[([^"\]\n]*\([^\)\n]*\)[^"\]\n]*)\]', r'["\1"]', code)

        return code

    @classmethod
    def validate_mermaid_syntax(cls, code: str) -> Tuple[bool, str]:
        """
        Validates Mermaid diagram syntax.
        Checks for valid header, delimiter matching, and structural completeness.
        Returns (is_valid, error_message).
        """
        if not code or not code.strip():
            return False, "Diagram code is empty."

        clean = cls.sanitize_mermaid_code(code).strip()
        lines = [line.strip() for line in clean.split("\n") if line.strip() and not line.strip().startswith("%%")]
        if not lines:
            return False, "Diagram contains no executable Mermaid statements."

        valid_headers = (
            "graph", "flowchart", "sequenceDiagram", "classDiagram",
            "stateDiagram-v2", "stateDiagram", "erDiagram", "gantt", "pie"
        )
        header_line = lines[0].strip()
        if not any(header_line.startswith(h) for h in valid_headers):
            return False, f"Invalid Mermaid header '{header_line}'. Must start with one of: {', '.join(valid_headers)}."

        # Verify balanced quotes and brackets across lines
        for idx, line in enumerate(lines, 1):
            # Check quotes
            quotes = len(re.findall(r'(?<!\\)"', line))
            if quotes % 2 != 0:
                return False, f"Line {idx} has unclosed quotes: {line}"

            # Check brackets outside quotes
            unquoted = re.sub(r'"[^"]*"', '', line)
            for open_b, close_b in [('[', ']'), ('(', ')'), ('{', '}')]:
                if unquoted.count(open_b) != unquoted.count(close_b):
                    return False, f"Line {idx} has mismatched bracket '{open_b}{close_b}': {line}"

        # Ensure multi-line structural content (not just a single header)
        if len(lines) < 2 and not any(h in header_line for h in ["pie", "gantt"]):
            return False, "Diagram contains only a header line with no components or connections."

        return True, ""

    @classmethod
    def generate_diagram_from_context(cls, question: str, 
                                      context_chunks: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Synthesizes a relevant Mermaid diagram strictly from the question and retrieved PDF context.
        Returns:
            (mermaid_code, diagram_title, info_or_error_message)
        If the PDF lacks sufficient architectural/relational details, returns (None, None, message).
        """
        unavailable = "The uploaded PDF does not contain enough architectural or workflow details to construct a reliable diagram for this question."
        ignored = set(
            ("a an and as based create describe diagram draw explain for from generate give how "
             "illustrate include in is labeled labelled make neat of on or pdf plot provide question "
             "show sketch the to using visualize what with works flowchart schematic graph chart").split()
        )
        topic = set(re.findall(r"\b[a-z]{2,}\b", question.lower())) - ignored
        if not topic:
            return None, None, unavailable
        related_terms = topic | {word[:-3] + "e" for word in topic if len(word) > 5 and word.endswith("ing")}

        for chunk in context_chunks:
            passage = chunk.get("text", "")
            words = set(re.findall(r"\b[a-z]{2,}\b", passage.lower()))
            if len(topic & words) < min(2, len(topic)):
                continue

            for block in re.finditer(r"(?im)(?:^[ \t]*step[ \t]+\d+[ \t]*[:.)-][ \t]*\S[^\n]*(?:\n|$))+", passage):
                steps = re.findall(r"(?im)^[ \t]*step[ \t]+(\d+)", block.group())
                numbers = [int(number) for number in steps]
                heading = passage[:block.start()].rstrip().split("\n")[-1]
                block_words = set(re.findall(r"\b[a-z]{2,}\b", (heading + " " + block.group()).lower()))
                if (
                    related_terms & block_words
                    and 2 <= len(numbers) <= 12
                    and all(right == left + 1 for left, right in zip(numbers, numbers[1:]))
                    and not re.search(r"\b(?:if|otherwise|goto|go to|return to)\b", block.group(), re.I)
                ):
                    labels = [line.strip() for line in block.group().splitlines()]
                    return cls._render_flowchart(labels), "Workflow from PDF", None

            for line in passage.splitlines():
                if not related_terms.intersection(re.findall(r"\b[a-z]{2,}\b", line.lower())):
                    continue
                labels = [label.strip() for label in re.split(r"\s*(?:→|->)\s*", line)]
                if 2 <= len(labels) <= 12 and all(0 < len(label) <= 120 for label in labels):
                    return cls._render_flowchart(labels), "Flow from PDF", None

            for mapping in re.finditer(
                r"(?im)(?:^|(?<=\. ))[ \t]*([a-z][^.!?\n]{0,80}?\bmaps)[ \t]+"
                r"([^.!?\n]{1,80}?)\s+(?:to|onto)\s+([^.!?\n]{1,80})(?=[.!?\n]|$)",
                passage,
            ):
                if related_terms.intersection(re.findall(r"\b[a-z]{2,}\b", mapping.group().lower())):
                    action, source, target = (part.strip() for part in mapping.groups())
                    return cls._render_flowchart([source, target], action), "Mapping from PDF", None

            for relationship in re.finditer(
                r"(?im)(?:^|(?<=\. ))[ \t]*([a-z][^.!?\n]{0,65}?)\s+"
                r"(consists of|contains|includes|connects to|transitions to|leads to|flows into)"
                r"\s+([^.!?\n]{1,115})(?=[.!?\n]|$)",
                passage,
            ):
                source, action, target = (part.strip() for part in relationship.groups())
                if related_terms.intersection(re.findall(r"\b[a-z]{2,}\b", source.lower())):
                    return cls._render_flowchart([source, target], action), "Relationship from PDF", None

        return None, None, unavailable

    @staticmethod
    def _render_spec(spec: DiagramSpec) -> str:
        """Quote extracted text before inserting it into Mermaid syntax."""
        def escape_label(label: str) -> str:
            return re.sub(r'[#"<>&|\x60]', lambda match: f"#{ord(match.group())};", label)

        lines = ["flowchart TD"]
        for index, label in enumerate(spec.labels):
            left, right = ("{", "}") if spec.decision and index == 0 else ("[", "]")
            lines.append(f'    N{index}{left}"{escape_label(label)}"{right}')
        for source, target, action, directed in spec.edges:
            link = "-->" if directed else "---"
            caption = f'|"{escape_label(action)}"|' if action else ""
            lines.append(f"    N{source} {link}{caption} N{target}")
        return "\n".join(lines)

    @classmethod
    def generate_fallback(cls, question: str, chunks: List[Dict[str, Any]], kind: str):
        spec, source = extract_diagram(question, chunks, kind)
        if spec is None:
            detail = (
                "named components and their relationships"
                if kind == "block"
                else "an explicit sequence of steps or both outcomes of a decision"
            )
            return "", f"The retrieved PDF text does not describe {detail} clearly enough to draw this diagram.", None
        return cls._render_spec(spec), None, source

    @classmethod
    def _render_flowchart(cls, labels: List[str], action: str = "") -> str:
        return cls._render_spec(DiagramSpec(
            labels, [(index, index + 1, action, True) for index in range(len(labels) - 1)]
        ))

    @classmethod
    def render_flowchart_svg(cls, code: str, title: str) -> Optional[str]:
        """Render the engine's Mermaid flowcharts as local, scalable images."""
        lines = cls.sanitize_mermaid_code(code).splitlines()
        if not lines or lines[0].strip() != "flowchart TD":
            return None

        nodes = []
        edges = []
        decision = False
        for line in lines[1:]:
            node = re.fullmatch(r'\s*N(\d+)([\[{])"([^"]+)"([\]}])\s*', line)
            if node and int(node[1]) == len(nodes):
                if node[2] == "{" and node[4] == "}" and not nodes:
                    decision = True
                elif (node[2], node[4]) != ("[", "]"):
                    return None
                nodes.append(node[3])
                continue
            edge = re.fullmatch(r'\s*N(\d+)\s*(-->|---)(?:\|"([^"]+)"\|)?\s*N(\d+)\s*', line)
            if not edge:
                return None
            edges.append((int(edge[1]), int(edge[4]), edge[3] or "", edge[2] == "-->"))
        if not 2 <= len(nodes) <= 12 or len(edges) != len(nodes) - 1:
            return None
        destinations = [target for _, target, _, _ in edges]
        ordered = destinations == list(range(1, len(nodes)))
        linear = ordered and [source for source, _, _, _ in edges] == list(range(len(edges)))
        split = ordered and all(source == 0 for source, _, _, _ in edges)
        if (not linear and not split) or (decision and (not split or len(nodes) != 3)):
            return None

        def wrap_label(label: str, columns: int) -> List[str]:
            decoded = re.sub(r"#(34|35|38|60|62|96|124);", lambda match: chr(int(match[1])), label)
            return wrap(decoded, width=columns) or [""]

        def text_rows(rows: List[str], x: int, top: int, size: int, anchor: str) -> List[str]:
            return [
                f'<text x="{x}" y="{top + index * 20}" font-size="{size}" '
                f'text-anchor="{anchor}">{escape(row)}</text>'
                for index, row in enumerate(rows)
            ]

        def rectangle(x: int, top: int, width: int, height: int) -> str:
            return (
                f'<rect x="{x}" y="{top}" width="{width}" height="{height}" rx="10" '
                'fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>'
            )

        def arrow(x: int, y: int) -> str:
            return f'<path d="M{x - 5} {y - 9} H{x + 5} L{x} {y} Z" fill="#475569"/>'

        elements = []
        width = 640
        top = 18
        if split and len(nodes) > 2:
            child_count = len(nodes) - 1
            width = max(640, child_count * 225 + 20)
            middle = width // 2
            parent_rows = wrap_label(nodes[0], 38)
            parent_height = 40 + 20 * len(parent_rows)
            parent_bottom = top + parent_height
            if decision:
                elements.append(
                    f'<polygon points="{middle},{top} {middle + 225},{top + parent_height // 2} '
                    f'{middle},{parent_bottom} {middle - 225},{top + parent_height // 2}" '
                    'fill="#fff7ed" stroke="#b45309" stroke-width="2"/>'
                )
            else:
                elements.append(rectangle(middle - 230, top, 460, parent_height))
            elements.extend(text_rows(parent_rows, middle, top + 35, 15, "middle"))

            shared = edges[0][2] if len({edge[2] for edge in edges}) == 1 else ""
            shared_rows = wrap_label(shared, 38) if shared else []
            branch_y = parent_bottom + 28 + 20 * len(shared_rows)
            child_top = branch_y + 37
            child_xs = [(width * (2 * index + 1)) // (2 * child_count) for index in range(child_count)]
            elements.append(
                f'<path d="M{middle} {parent_bottom} V{branch_y} '
                f'M{child_xs[0]} {branch_y} H{child_xs[-1]}" fill="none" stroke="#475569" stroke-width="2"/>'
            )
            elements.extend(text_rows(shared_rows, middle + 12, parent_bottom + 19, 13, "start"))
            child_rows = [wrap_label(node, 23) for node in nodes[1:]]
            child_height = 24 + 20 * max(map(len, child_rows))
            for child_x, rows, (_, _, label, directed) in zip(child_xs, child_rows, edges):
                elements.append(
                    f'<path d="M{child_x} {branch_y} V{child_top - (8 if directed else 0)}" '
                    'stroke="#475569" stroke-width="2"/>'
                )
                if directed:
                    elements.append(arrow(child_x, child_top))
                if label and not shared:
                    elements.extend(text_rows([label], child_x + 9, branch_y + 18, 13, "start"))
                elements.append(rectangle(child_x - 103, child_top, 206, child_height))
                elements.extend(text_rows(rows, child_x, child_top + 24, 14, "middle"))
            top = child_top + child_height
        else:
            for index, node in enumerate(nodes):
                rows = wrap_label(node, 48)
                height = 24 + 20 * len(rows)
                elements.append(rectangle(70, top, 500, height))
                elements.extend(text_rows(rows, 320, top + 24, 15, "middle"))
                top += height
                if index < len(edges):
                    _, _, label, directed = edges[index]
                    edge_rows = wrap_label(label, 32) if label else []
                    bottom = top + max(34, 18 + 20 * len(edge_rows))
                    elements.append(
                        f'<path d="M320 {top} V{bottom - (8 if directed else 0)}" '
                        'stroke="#475569" stroke-width="2"/>'
                    )
                    if directed:
                        elements.append(arrow(320, bottom))
                    elements.extend(text_rows(edge_rows, 332, top + 17, 13, "start"))
                    top = bottom

        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {top + 18}" '
            f'width="{width}" height="{top + 18}" role="img">'
            f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>'
            '<g font-family="sans-serif" fill="#0f172a">'
            + "".join(elements) + "</g></svg>"
        )
