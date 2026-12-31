"""Tables as text, Markdown and HTML."""

from html import escape

from ..core.num import Num
from ..error_propagation.measurement import Measurement
from .columns import _shown

__all__ = []


def heading(name, column):
    return f"{name} [{column.unit}]" if column._units else str(name)


def cells(table, rows, digits):
    """(headings, rows of texts, which columns are numbers)."""
    names = table.columns
    columns = [table._columns[name] for name in names]
    texts = [["" if v is None else _shown(v, digits) for v in c._values[:rows]] for c in columns]
    right = [all(v is None or isinstance(v, (Num, Measurement)) for v in c._values[:rows]) for c in columns]
    return [heading(n, c) for n, c in zip(names, columns)], [list(row) for row in zip(*texts)], right


def as_text(table, rows, digits):
    """Columns side by side."""
    top, body, right = cells(table, rows, digits)
    width = [max(len(row[k]) for row in [top] + body) for k in range(len(top))]
    lines = ["  ".join(t.rjust(w) if r else t.ljust(w) for t, w, r in zip(row, width, right)).rstrip() for row in [top] + body]
    left = len(table) - len(body)
    if left:
        lines.append(f"... and {left} more row{'s' * (left > 1)}")
    return "\n".join(lines)


def as_markdown(table, digits):
    top, body, right = cells(table, None, digits)
    rows = [top] + [["---:" if r else "---" for r in right]] + body
    return "\n".join("| " + " | ".join(t.replace("|", r"\|").replace("\n", " ") if i != 1 else t for t in row) + " |" for i, row in enumerate(rows))


def as_html(table, rows, digits):
    top, body, right = cells(table, rows, digits)

    def line(row, tag):
        return "<tr>" + "".join(f'<{tag} style="text-align:{"right" if r else "left"}">{escape(t)}</{tag}>' for t, r in zip(row, right)) + "</tr>"
    left = len(table) - len(body)
    more = f"<p>... and {left} more row{'s' * (left > 1)}</p>" if left else ""
    return f"<table><thead>{line(top, 'th')}</thead><tbody>{''.join(line(row, 'td') for row in body)}</tbody></table>{more}"
