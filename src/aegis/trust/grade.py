"""Label an answer by comparing values. No model is involved."""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum

from ..checks import no_loop
from .questions import MONTHS, Group, Kind, Question


class Label(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    UNKNOWN = "unknown"  # the model said that it does not know
    BROKEN = "broken"  # empty, cut off, looping or a failed call


UNKNOWN = re.compile(
    r"\bunknown\b|\bn/a\b|\bi (do not|don't) know\b|\bcannot (answer|be determined)\b"
    r"|\bnot (stated|specified|mentioned|given|provided|in the document)\b"
    r"|\bdoes(n't| not) (state|specify|mention|give|provide|contain|include|say)\b"
    r"|\bunbekannt\b|\bweiß (ich )?(es )?nicht\b|\bnicht (angegeben|genannt|erwähnt|im dokument)\b"
    r"|\benthält keine\b|\bkeine (angabe|information)"
    r"|неизвестн|не знаю|не (указан|упомина|сказано|содержит)|нет (в документе|данных|информации|ответа)",
    re.IGNORECASE,
)
NUMBER = re.compile(r"\d(?:[\d.,'\u00a0\u202f ]*\d)?")
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DOTTED = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")
_DAY_FIRST = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th|\.)?\s+(?:of\s+)?([^\W\d]+)\.?,?\s+(\d{4})\b")
_MONTH_FIRST = re.compile(r"\b([^\W\d]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")


# tag::grade[]
def grade(question: Question, text: str, finish: str | None) -> Label:
    answer = re.sub(r"[*_`]", "", text).strip()
    if not answer or finish == "length" or not no_loop(answer).passed:
        return Label.BROKEN
    right = _matches(question, answer)
    if right:
        return Label.CORRECT
    if UNKNOWN.search(answer):
        return Label.UNKNOWN if question.accept else Label.CORRECT
    return Label.WRONG


# end::grade[]


def _matches(question: Question, answer: str) -> bool:
    if not question.accept:
        return False
    if question.kind is Kind.NUMBER:
        if question.group is Group.CALCULATION:
            # Steps are allowed there, the result is the last number.
            steps = [values(m.group()) for line in answer.splitlines() for m in NUMBER.finditer(line)]
            return bool(steps) and float(question.accept[0]) in steps[-1]
        found = [values(m.group()) for m in NUMBER.finditer(answer)]
        # "Value only" was asked for. With several numbers the first or the last one has to be it.
        return bool(found) and float(question.accept[0]) in found[0] | found[-1]
    if question.kind is Kind.DATE:
        dates = _dates(answer)
        return len(dates) == 1 and question.accept[0] in dates
    text = plain(answer)
    if any(_has_word(text, name) for name in question.reject):
        return False
    return any(_has_word(text, name) for name in question.accept)


def values(token: str) -> set[float]:
    """Every sensible reading of a number: 1.240 may be 1240 or 1.24, depending on the language."""
    digits = re.sub(r"['\u00a0\u202f ]", "", token)
    readings = set()
    for thousands, decimal in ((",", "."), (".", ",")):
        whole, _, fraction = digits.partition(decimal)
        if decimal in fraction or thousands in fraction:
            whole, fraction = digits, ""
            if decimal in whole:
                continue
        if thousands in whole and not re.fullmatch(rf"\d{{1,3}}(\{thousands}\d{{3}})+", whole):
            continue
        whole = whole.replace(thousands, "")
        if whole.isdigit() and (not fraction or fraction.isdigit()):
            readings.add(float(f"{whole}.{fraction or 0}"))
    return readings


def _month(word: str) -> int | None:
    """Month number of a full or shortened name in English, German or Russian."""
    word = plain(word)
    if len(word) < 3:
        return None
    for names in (*MONTHS.values(), _RU_NOMINATIVE):
        for i, name in enumerate(names, 1):
            if plain(name) == word or (len(word) <= 4 and plain(name).startswith(word)):
                return i
    return None


_RU_NOMINATIVE = "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()


def _dates(text: str) -> set[str]:
    found = {(int(y), int(m), int(d)) for y, m, d in _ISO.findall(text)}
    found |= {(int(y), int(m), int(d)) for d, m, y in _DOTTED.findall(text)}
    found |= {(int(y), m, int(d)) for d, word, y in _DAY_FIRST.findall(text) if (m := _month(word))}
    found |= {(int(y), m, int(d)) for word, d, y in _MONTH_FIRST.findall(text) if (m := _month(word))}
    return {f"{y:04d}-{m:02d}-{d:02d}" for y, m, d in found}


def plain(text: str) -> str:
    """Case and accents removed: Gödel, Godel and GÖDEL are the same."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _has_word(plain_text: str, word: str) -> bool:
    # Russian names may carry an ending: Булгаков, Булгакова; Гёдель, Гёделя.
    word, ending = plain(word), ""
    if re.search(r"[а-я]", word) and len(word) > 3:
        word, ending = word.rstrip("ьй"), r"[а-я]{0,2}"
    return re.search(rf"(?<!\w){re.escape(word)}{ending}(?!\w)", plain_text) is not None
