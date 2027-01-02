"""Everything held on a question: state law, then county property tax, then the tax department's guidance.

``find.answer`` stays state law only, because the staff hub holds a port of it that must match letter for letter.
"""
from __future__ import annotations

from tax_law import find, guidance, property
from tax_law.corpus import LATEST_SESSION

#: What ``find`` says it does not hold, and this does.
_HELD_HERE = ("Property tax is set by each county", "Tax department guidance")


def answer(question: str, year: int, as_of: int = LATEST_SESSION) -> str:
    state = find.answer(question, year, as_of)
    head, _, notes = state.partition("\n\n## Not held here\n")
    notes = [n for n in notes.splitlines() if n and not any(h in n for h in _HELD_HERE)]
    county = property.answer(question, year)
    parts = [county, head] if county else [head]                     # a property tax question: the state code is the side matter
    parts.append(guidance.answer(question))
    if notes:
        parts.append("## Not held here\n" + "\n".join(notes))
    return "\n\n".join(p for p in parts if p)


def text(number: str, word: str | None = None) -> str:
    """A section of state or county law, or a guidance document, by its number."""
    if keys := guidance.named(number):
        return guidance.document_text(keys[0], word)
    if (m := property.SECTION.search(number)) and m[1].upper() in property.sections():
        return property.section_text(m[1].upper(), word)
    return "\n\n".join(p for p in (find.section_text(number, word), "" if word else guidance.on_section(number)) if p)
