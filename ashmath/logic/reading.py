"""Reads statements such as "p and q -> r", and writes them."""

import re

# ---------------------------------------------------------------------------
# A statement is kept as a tree of tuples:
#     ("var", name)   ("true",)   ("false",)   ("not", a)
#     ("and", a, b, ...)   ("or", a, b, ...)   ("xor", a, b, ...)
#     ("->", a, b)   ("<->", a, b)
# In modal logic also (("box", agent), a) and (("diamond", agent), a), where the agent is "" if there is only one.
# In paraconsistent logic also ("@", a), for "a is consistent".
# An "and" is never directly inside another "and", and the same goes for "or"
# and "xor", so a long chain is flat and doesn't need deep recursion. Only with flat=False are
# there just two parts, as in the text, for logics where the order matters.
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|&&|\|\||[^\W\d]\w*|[01](?!\w)|\S)")

_MODAL_TOKEN = re.compile(r"\s*(\[\s*\w*\s*\]|<\s*\w*\s*>)")

_WORDS = {"~": "not", "!": "not", "¬": "not", "&": "and", "&&": "and", "∧": "and", "|": "or", "||": "or",
          "∨": "or", "^": "xor", "⊕": "xor", "=>": "->", "→": "->", "⇒": "->", "implies": "->",
          "<=>": "<->", "↔": "<->", "⇔": "<->", "iff": "<->", "True": "true", "False": "false",
          "1": "true", "0": "false", "⊤": "true", "⊥": "false"}

_KEYWORDS = {"not", "and", "or", "xor", "true", "false", "->", "<->", "(", ")"}

_STRENGTH = {"<->": 1, "->": 2, "or": 3, "xor": 4, "and": 5, "not": 6}      # the higher ones go first

_SYMBOLS = {"not": "¬", "and": "∧", "or": "∨", "xor": "⊕", "->": "→", "<->": "↔", "true": "⊤", "false": "⊥"}


def _is_name(text):
    return isinstance(text, str) and text.isidentifier() and text not in _KEYWORDS and text not in _WORDS


def _joined(op, parts):
    """The parts with "and", "or" or "xor" between them, as a flat tree."""
    flat = []
    for part in parts:
        flat.extend(part[1:] if part[0] == op else (part,))
    return (op, *flat)


def _sign(token):
    """What a sign of modal logic stands for, such as ("box", "a") for "[a]", or None if it is something else."""
    if token in ("box", "□", "diamond", "◇"):
        return ("box" if token in ("box", "□") else "diamond"), ""
    if token[0] + token[-1] in ("[]", "<>"):
        return ("box" if token[0] == "[" else "diamond"), token[1:-1].strip()
    return None


def _read(text, modal=False, flat=True, consistency=False):
    tokens, end = [], 0
    while text[end:].strip():
        found = modal and _MODAL_TOKEN.match(text, end) or _TOKEN.match(text, end)
        tokens.append((_WORDS.get(found[1], found[1]), found[1], found.start(1)))
        end = found.end()
    tokens.append(("", "", len(text)))
    place = 0

    def problem():
        _, written, at = tokens[place]
        if not written:
            return ValueError(f"{text!r} ends too early" if text.strip() else "the text is empty")
        return ValueError(f"didn't expect {written!r} at place {at + 1} of {text!r}")

    def operand():
        nonlocal place
        if tokens[place][0] == "not":
            place += 1
            return ("not", operand())
        if consistency and tokens[place][0] in ("@", "∘"):
            place += 1
            return ("@", operand())
        token = tokens[place][0]
        sign = _sign(token) if modal and token not in ("", "<->") else None
        if sign:
            place += 1
            return (sign, operand())
        if token == "(":
            place += 1
            tree = level(1)
            if tokens[place][0] != ")":
                raise problem()
        elif token in ("true", "false"):
            tree = (token,)
        elif _is_name(token):
            tree = ("var", token)
        else:
            raise problem()
        place += 1
        return tree

    def level(strength):
        """Everything that is joined by operations of at least this strength."""
        nonlocal place
        if strength == 6:
            return operand()
        op = next(name for name, s in _STRENGTH.items() if s == strength)
        parts = [level(strength + 1)]
        while tokens[place][0] == op:
            place += 1
            parts.append(level(strength + 1))
        if len(parts) == 1:
            return parts[0]
        if op == "->":                              # a -> b -> c is a -> (b -> c)
            tree = parts.pop()
            while parts:
                tree = (op, parts.pop(), tree)
            return tree
        if op == "<->":
            tree = parts[0]
            for part in parts[1:]:
                tree = (op, tree, part)
            return tree
        if flat:
            return _joined(op, parts)
        tree = parts[0]
        for part in parts[1:]:
            tree = (op, tree, part)
        return tree

    try:
        tree = level(1)
    except RecursionError:
        raise ValueError("the text has too many brackets inside each other") from None
    if place < len(tokens) - 1:
        raise problem()
    return tree


def _write(tree, symbols=False):
    """The statement as text, with the brackets it needs."""
    op = tree[0]
    if op == "var":
        return tree[1]
    if op in ("true", "false"):
        return _SYMBOLS[op] if symbols else op
    texts = []
    for part in tree[1:]:
        text = _write(part, symbols)
        # Some brackets aren't needed but help: (p and q) or r, and a -> (b -> c).
        if part[0] == "not":
            needed = False
        else:
            needed = part[0] in _STRENGTH and (op not in ("->", "<->") or _STRENGTH[part[0]] <= 2)
        texts.append(f"({text})" if needed else text)
    if isinstance(op, tuple):
        kind, agent = op
        if symbols and not agent:
            return ("□" if kind == "box" else "◇") + texts[0]
        return (f"[{agent}]" if kind == "box" else f"<{agent}>") + texts[0]
    if op == "not":
        return ("¬" if symbols else "not ") + texts[0]
    if op == "@":
        return ("∘" if symbols else "@") + texts[0]
    return f" {_SYMBOLS[op] if symbols else op} ".join(texts)
