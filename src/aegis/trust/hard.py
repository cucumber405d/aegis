"""Hard requests with a computed answer: documents with several steps and programs to read.

Difficulty is not labelled here. A request is hard where the small model fails.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Callable
from enum import StrEnum

from ..types import Frozen
from .questions import LANGUAGES, SURNAMES, Kind, date_text

VERSION = 1  # raise it when tasks or grading change


class Family(StrEnum):
    EDITIONS = "editions"
    TARIFF = "tariff"
    LOOKUP = "lookup"
    LOOP = "loop"
    ALIAS = "alias"
    RECURSION = "recursion"


DOCUMENTS = (Family.EDITIONS, Family.TARIFF, Family.LOOKUP)


class HardQuestion(Frozen):
    id: str
    family: Family
    size: int  # 1 to 3
    language: str
    prompt: str
    ask: str  # the bare question, for the report
    accept: tuple[str, ...]
    kind: Kind = Kind.NUMBER
    options: tuple[str, ...] = ()

    @property
    def group(self) -> Family:
        return self.family


RULES = {
    "en": "You may show your steps. Write only the number on the last line.",
    "de": "Du darfst den Lösungsweg zeigen. Schreibe in die letzte Zeile nur die Zahl.",
    "ru": "Можно показать ход решения. В последней строке напиши только число.",
}
PRINTS = {
    "en": "What does this Python program print?",
    "de": "Was gibt dieses Python-Programm aus?",
    "ru": "Что выведет эта программа на Python?",
}


def generate_hard(per_family: int, seed: int) -> list[HardQuestion]:
    """The same seed gives the same questions. Sizes and languages change in turn, every pair occurs."""
    rng = random.Random(seed)
    questions = []
    for family, make in MAKERS.items():
        for i in range(per_family):
            size, language = i % 3 + 1, LANGUAGES[i // 3 % len(LANGUAGES)]
            if family in DOCUMENTS:
                document, ask, answer = make(rng, size, language)
                body = f"<document>\n{document}\n</document>\n\n{ask}"
            else:
                program, answer = make(rng, size)
                ask = PRINTS[language]
                body = f"{ask}\n\n```python\n{program}\n```"
            questions.append(
                HardQuestion(
                    id=f"{family}-{i + 1}",
                    family=family,
                    size=size,
                    language=language,
                    prompt=f"{body}\n{RULES[language]}",
                    ask=ask if family in DOCUMENTS else f"{ask} ({family}, size {size})",
                    accept=(str(answer),),
                )
            )
    return questions


# --- documents ---

EDITIONS = {
    "en": (
        "Fee schedule. An edition replaces only the fees that it names, from the day it takes effect. "
        "All other fees stay as they were.",
        "Edition in effect from {day}: {fees}.",
        "class {name} {fee} EUR",
        "Which fee in EUR applied to class {name} on {day}?",
    ),
    "de": (
        "Gebührenordnung. Eine Fassung ersetzt nur die Gebühren, die sie nennt, ab dem Tag ihres Inkrafttretens. "
        "Alle anderen Gebühren bleiben, wie sie waren.",
        "Fassung gültig ab {day}: {fees}.",
        "Klasse {name} {fee} EUR",
        "Welche Gebühr in EUR galt für Klasse {name} am {day}?",
    ),
    "ru": (
        "Порядок сборов. Редакция заменяет только те сборы, которые в ней названы, со дня вступления в силу. "
        "Остальные сборы остаются прежними.",
        "Редакция действует с {day} года: {fees}.",
        "класс {name} {fee} евро",
        "Какой сбор в евро действовал для класса {name} {day} года?",
    ),
}


def _editions(rng: random.Random, size: int, language: str) -> tuple[str, str, int]:
    intro, line, item, ask = EDITIONS[language]
    names = [f"{letter}{rng.randrange(10, 100)}" for letter in rng.sample("ABCDEFGHKLMNPRST", 3 + 2 * size)]
    days = sorted(rng.sample(range(0, 5000), 2 + 2 * size))
    start = dt.date(2010, 1, 1)
    asked = rng.choice(names)
    # Between two editions and never on the day of a change.
    at = rng.randrange(1, len(days))
    upper = days[at + 1] if at + 1 < len(days) else days[at] + 400
    moment = (days[at] + upper) // 2 if upper - days[at] > 1 else days[at]
    fees: dict[str, int] = {}
    editions, answer = [], 0
    for i, day in enumerate(days):
        named = names if i == 0 else rng.sample(names, rng.randrange(1, len(names) - 1))
        fresh = {name: rng.randrange(21, 400) for name in named}
        fees |= fresh
        if day <= moment:
            answer = fees[asked]
        listed = ", ".join(item.format(name=n, fee=f) for n, f in fresh.items())
        editions.append(line.format(day=date_text(start + dt.timedelta(days=day), language), fees=listed))
    if size == 3:
        rng.shuffle(editions)
    question = ask.format(name=asked, day=date_text(start + dt.timedelta(days=moment), language))
    return "\n".join([intro, *editions]), question, answer


TARIFF = {
    "en": (
        "Rules for renting halls.\n"
        "1. Rent per day: {prices}.\n"
        "2. From day {long} on, each day costs half of the rent per day.\n"
        "3. Clubs get {club} percent off the whole rent. The discount does not apply to other charges.\n"
        "4. Whoever books less than {notice} days ahead pays a surcharge of {late} EUR once.\n"
        "5. Cleaning costs {clean} EUR once. It is free of charge for bookings of {free} days or fewer.\n"
        "6. The deposit of {deposit} EUR is returned and is not part of the price.",
        "class {name} {price} EUR",
        "{who} books a hall of class {name} for {days} days, {ahead} days ahead. What is the price in EUR?",
        ("A club", "A company"),
    ),
    "de": (
        "Regeln für die Miete von Sälen.\n"
        "1. Miete pro Tag: {prices}.\n"
        "2. Ab dem Tag {long} kostet jeder Tag die Hälfte der Tagesmiete.\n"
        "3. Vereine erhalten {club} Prozent Rabatt auf die gesamte Miete. Für andere Kosten gilt der Rabatt nicht.\n"
        "4. Wer weniger als {notice} Tage im Voraus bucht, zahlt einmalig {late} EUR Zuschlag.\n"
        "5. Die Reinigung kostet einmalig {clean} EUR. Bei Buchungen bis {free} Tage ist sie kostenlos.\n"
        "6. Die Kaution von {deposit} EUR wird zurückgezahlt und gehört nicht zum Preis.",
        "Klasse {name} {price} EUR",
        "{who} bucht einen Saal der Klasse {name} für {days} Tage, {ahead} Tage im Voraus. Was ist der Preis in EUR?",
        ("Ein Verein", "Eine Firma"),
    ),
    "ru": (
        "Правила аренды залов.\n"
        "1. Аренда в день: {prices}.\n"
        "2. Начиная с дня номер {long} каждый день стоит половину дневной аренды.\n"
        "3. Клубы получают скидку {club} процентов на всю аренду. На другие платежи скидка не действует.\n"
        "4. Кто бронирует менее чем за {notice} дн., платит один раз надбавку {late} евро.\n"
        "5. Уборка стоит один раз {clean} евро. При аренде на {free} дн. и меньше она бесплатна.\n"
        "6. Залог {deposit} евро возвращается и в цену не входит.",
        "класс {name} {price} евро",
        "{who} бронирует зал класса {name} на {days} дн. за {ahead} дн. до начала. Какова цена в евро?",
        ("Клуб", "Компания"),
    ),
}


def _tariff(rng: random.Random, size: int, language: str) -> tuple[str, str, int]:
    text, item, ask, customers = TARIFF[language]
    names = rng.sample("ABCDEFGH", 4)
    prices = dict(zip(names, rng.sample(range(80, 600, 40), 4), strict=True))  # half and percent stay whole
    free, long = rng.randrange(2, 4), rng.randrange(5, 8)
    rules = {
        "long": long,
        "club": rng.choice((10, 15, 20, 25, 30)),
        "notice": rng.randrange(10, 22),
        "late": rng.randrange(25, 95, 5),
        "clean": rng.randrange(35, 120, 5),
        "free": free,
        "deposit": rng.randrange(200, 900, 50),
    }
    name = rng.choice(names)
    club, late = size >= 2, size == 3
    # Size 1: cleaning only. Size 2: long stay and club. Size 3: also booked too late.
    days = rng.randrange(free + 1, long) if size == 1 else rng.randrange(long + 1, long + 6)
    ahead = (
        rng.randrange(2, rules["notice"])
        if late
        else rng.randrange(rules["notice"] + 1, rules["notice"] + 30)
    )
    rent = prices[name] * min(days, long - 1) + prices[name] // 2 * max(0, days - long + 1)
    if club:
        rent = rent * (100 - rules["club"]) // 100
    answer = rent + (rules["late"] if late else 0) + (rules["clean"] if days > free else 0)
    listed = ", ".join(item.format(name=n, price=p) for n, p in prices.items())
    question = ask.format(who=customers[0 if club else 1], name=name, days=days, ahead=ahead)
    return text.format(prices=listed, **rules), question, answer


LOOKUP = {
    "en": (
        "Staff list.",
        "{a} works in department {n}.",
        "Department {n} is led by {a}.",
        "The stand-in for {a} is {b}.",
        "{a} sits in room {n}.",
        "Start with {a}. {steps} In which room does the last person sit?",
        "Go to the head of this person's department.",
        "Go to this person's stand-in.",
    ),
    "de": (
        "Personalliste.",
        "{a} arbeitet in Abteilung {n}.",
        "Abteilung {n} wird von {a} geleitet.",
        "Die Vertretung von {a} ist {b}.",
        "{a} sitzt in Raum {n}.",
        "Beginne mit {a}. {steps} In welchem Raum sitzt die letzte Person?",
        "Gehe zur Leitung der Abteilung dieser Person.",
        "Gehe zur Vertretung dieser Person.",
    ),
    "ru": (
        "Список сотрудников.",
        "{a} работает в отделе {n}.",
        "Отделом {n} руководит {a}.",
        "Замещает сотрудника {a} сотрудник {b}.",
        "{a} сидит в комнате {n}.",
        "Начни с сотрудника {a}. {steps} В какой комнате сидит последний человек?",
        "Перейди к руководителю отдела этого человека.",
        "Перейди к тому, кто замещает этого человека.",
    ),
}


def _lookup(rng: random.Random, size: int, language: str) -> tuple[str, str, int]:
    title, works, leads, stands, sits, ask, to_head, to_stand_in = LOOKUP[language]
    people = rng.sample(SURNAMES, 6 + 3 * size)
    departments = rng.sample(range(10, 99), 1 + size)
    member = {p: departments[i % len(departments)] for i, p in enumerate(people)}
    head = {d: rng.choice([p for p in people if member[p] == d]) for d in departments}
    ring = rng.sample(people, len(people))
    stand_in = dict(zip(ring, [*ring[1:], ring[0]], strict=True))
    room = dict(zip(people, rng.sample(range(101, 399), len(people)), strict=True))
    lines = [
        *(works.format(a=p, n=d) for p, d in member.items()),
        *(leads.format(a=p, n=d) for d, p in head.items()),
        *(stands.format(a=a, b=b) for a, b in stand_in.items()),
        *(sits.format(a=p, n=r) for p, r in room.items()),
    ]
    rng.shuffle(lines)
    # A head leads to a head only through somebody else, so no step stands still.
    steps = [to_stand_in, to_head, to_stand_in, to_head, to_stand_in][-(2 * size - 1) :]
    while True:
        start = person = rng.choice(people)
        moved = True
        for step in steps:
            following = head[member[person]] if step == to_head else stand_in[person]
            moved &= following != person
            person = following
        if moved:
            break
    return "\n".join([title, *lines]), ask.format(a=start, steps=" ".join(steps)), room[person]


# --- programs ---


def _loop(rng: random.Random, size: int) -> tuple[str, int]:
    numbers = [rng.randrange(2, 60) for _ in range(1 + 4 * size)]
    m, d, k, p = rng.randrange(3, 6), rng.randrange(2, 5), rng.randrange(2, 9), rng.randrange(5, 10)
    last = first = rng.randrange(5, 40)
    total = 100  # never below zero: grading does not read a minus sign
    for n in numbers:
        if n % m == 0:
            total += n // d
            continue
        if n > last:
            total -= k
        last = n
        total += n % p
    program = f"""total = 100
last = {first}
for n in {numbers}:
    if n % {m} == 0:
        total += n // {d}
        continue
    if n > last:
        total -= {k}
    last = n
    total += n % {p}
print(total)"""
    return program, total


def _alias(rng: random.Random, size: int) -> tuple[str, int]:
    values = [rng.randrange(1, 10) for _ in range(4)]
    a = list(values)
    b = a
    lines = [f"a = {values}", "b = a"]
    for i in range(1 + 3 * size):
        x, y = rng.randrange(1, 10), rng.randrange(1, 10)
        kind = "copy" if i == 2 else rng.choice(("append", "set", "pop", "add", "extend", "swap"))
        if kind == "copy":
            b = a[:]
            lines.append("b = a[:]")
        elif kind == "append":
            b.append(x)
            lines.append(f"b.append({x})")
        elif kind == "set":
            a[0] = x
            lines.append(f"a[0] = {x}")
        elif kind == "pop":
            a.append(b.pop(0) + y)
            lines.append(f"a.append(b.pop(0) + {y})")
        elif kind == "add":
            a = [*a, x]
            lines.append(f"a = a + [{x}]")
        elif kind == "extend":
            a += [x, y]
            lines.append(f"a += [{x}, {y}]")
        else:
            a, b = b, a
            lines.append("a, b = b, a")
    lines.append("print(sum(a) * 100 + sum(b))")
    return "\n".join(lines), sum(a) * 100 + sum(b)


def _recursion(rng: random.Random, size: int) -> tuple[str, int]:
    fewest, most = ((3, 5), (6, 10), (11, 18))[size - 1]
    while True:  # an even number that is halved again and again would be a plain chain
        n, back, plus = rng.randrange(5, 100), rng.randrange(3, 6), rng.randrange(1, 5)
        calls: list[int] = []

        def f(n: int, seen: list[int] = calls, back: int = back, plus: int = plus) -> int:
            seen.append(n)
            if n < 4:
                return len(seen)
            if n % 2:
                return f(n // 2) + f(n - back)
            return f(n // 2) + plus

        answer = f(n)
        if n % 2 and fewest <= len(calls) <= most:
            break

    program = f"""def f(n, seen=[]):
    seen.append(n)
    if n < 4:
        return len(seen)
    if n % 2:
        return f(n // 2) + f(n - {back})
    return f(n // 2) + {plus}


print(f({n}))"""
    return program, answer


MAKERS: dict[Family, Callable] = {
    Family.EDITIONS: _editions,
    Family.TARIFF: _tariff,
    Family.LOOKUP: _lookup,
    Family.LOOP: _loop,
    Family.ALIAS: _alias,
    Family.RECURSION: _recursion,
}
