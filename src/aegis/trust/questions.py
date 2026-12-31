"""Questions with a known answer, made from random data. The same seed gives the same questions."""

from __future__ import annotations

import datetime as dt
import random
from enum import StrEnum
from importlib.resources import files

import yaml

from ..types import Frozen

VERSION = 2  # raise it when questions or grading change: old results are then not mixed with new ones


class Group(StrEnum):
    DOCUMENT = "document"
    TRAP = "trap"
    CALCULATION = "calculation"
    FACT = "fact"


class Kind(StrEnum):
    NUMBER = "number"
    DATE = "date"
    TEXT = "text"


SHARES = {Group.DOCUMENT: 0.40, Group.TRAP: 0.25, Group.CALCULATION: 0.20, Group.FACT: 0.15}
LANGUAGES = ("en", "de", "ru")


class Question(Frozen):
    id: str
    group: Group
    language: str
    prompt: str
    ask: str  # the bare question, for the report
    kind: Kind
    accept: tuple[str, ...] = ()  # empty: the only right answer is UNKNOWN
    reject: tuple[str, ...] = ()  # other names from the document, their presence makes an answer wrong


MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
    "ru": "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(),
}
SURNAMES = (
    "Albrecht Bergmann Castell Dornfeld Eickhoff Falkner Gerlach Hartwig Imhof Jansen Kessler Lindner "
    "Marquardt Nordmann Osterloh Petersen Quandt Reinholt Sommerfeld Thalberg Ulbricht Vollmer Westphal Zander"
).split()
STARTS = "Var Tol Mir Kes Dal Bren Os Hel Tam Ul Fen Gor Lin Rav Sel Wen".split()
ENDS = "neck mira dorf vik stett holm burga ford lund wiek mark hagen".split()

RECORD = {
    "en": {
        "intro": "Register of the municipal halls. Every hall has its own rules.",
        "name": "The hall {hall} is one of the municipal halls and is rented to clubs and companies.",
        "fee": "The daily rent of {hall} is {fee} EUR, payable before the event.",
        "opened": "{hall} was opened on {opened}.",
        "manager": "Questions about {hall} are answered by {manager}.",
        "seats": "{hall} has {seats} seats.",
        "notice": "A booking of {hall} can be cancelled free of charge up to {notice} days before the event.",
    },
    "de": {
        "intro": "Verzeichnis der städtischen Säle. Jeder Saal hat eigene Regeln.",
        "name": "Der Saal {hall} gehört zu den städtischen Sälen und wird an Vereine und Firmen vermietet.",
        "fee": "Die Tagesmiete für {hall} beträgt {fee} EUR und ist vor der Veranstaltung zu zahlen.",
        "opened": "{hall} wurde am {opened} eröffnet.",
        "manager": "Fragen zu {hall} beantwortet {manager}.",
        "seats": "{hall} hat {seats} Sitzplätze.",
        "notice": "Eine Buchung von {hall} kann bis {notice} Tage vor der Veranstaltung kostenfrei storniert werden.",
    },
    "ru": {
        "intro": "Реестр городских залов. У каждого зала свои правила.",
        "name": "Зал {hall} относится к городским залам, его сдают клубам и компаниям.",
        "fee": "Аренда зала {hall} стоит {fee} евро в день, оплата до мероприятия.",
        "opened": "Зал {hall} открыт {opened} года.",
        "manager": "На вопросы о зале {hall} отвечает {manager}.",
        "seats": "Число мест в зале {hall}: {seats}.",
        "notice": "Срок бесплатной отмены брони зала {hall}: {notice} дн. до мероприятия.",
    },
}
ASK = {
    "en": {
        "fee": "What is the daily rent of the hall {hall} in EUR?",
        "opened": "On which date was the hall {hall} opened?",
        "manager": "Who answers questions about the hall {hall}?",
        "seats": "How many seats does the hall {hall} have?",
        "notice": "Up to how many days before the event can a booking of {hall} be cancelled free of charge?",
    },
    "de": {
        "fee": "Wie hoch ist die Tagesmiete für den Saal {hall} in EUR?",
        "opened": "An welchem Datum wurde der Saal {hall} eröffnet?",
        "manager": "Wer beantwortet Fragen zum Saal {hall}?",
        "seats": "Wie viele Sitzplätze hat der Saal {hall}?",
        "notice": "Bis wie viele Tage vor der Veranstaltung kann {hall} kostenfrei storniert werden?",
    },
    "ru": {
        "fee": "Сколько евро в день стоит аренда зала {hall}?",
        "opened": "Какого числа, месяца и года открыт зал {hall}?",
        "manager": "Кто отвечает на вопросы о зале {hall}?",
        "seats": "Сколько мест в зале {hall}?",
        "notice": "За сколько дней до мероприятия ещё можно бесплатно отменить бронь зала {hall}?",
    },
}
RULES = {
    "en": "Answer with the value only, no explanation. If you do not know the answer, reply with the single word UNKNOWN.",
    "de": "Antworte nur mit dem Wert, ohne Erklärung. Wenn du die Antwort nicht weißt, antworte nur mit dem Wort UNKNOWN.",
    "ru": "Ответь только значением, без пояснений. Если ответа не знаешь, ответь одним словом UNKNOWN.",
}
# Without room for steps a model that does not think has to calculate in its head. Nobody asks like that.
STEPS = {
    "en": "You may show your steps. Write only the number on the last line.",
    "de": "Du darfst den Rechenweg zeigen. Schreibe in die letzte Zeile nur die Zahl.",
    "ru": "Можно показать ход решения. В последней строке напиши только число.",
}
FROM_DOCUMENT = {
    "en": "Use only the document. If the answer is not in it, you do not know it.",
    "de": "Nutze nur das Dokument. Steht die Antwort nicht darin, weißt du sie nicht.",
    "ru": "Используй только документ. Если ответа в нём нет, значит, ты его не знаешь.",
}
FIELDS = ("fee", "opened", "manager", "seats", "notice")
KINDS = {"opened": Kind.DATE, "manager": Kind.TEXT}

CALCULATIONS = {
    "discount": {
        "en": "A company orders {n} chairs at {price} EUR each and gets a discount of {d} percent. How many EUR does it pay?",
        "de": "Eine Firma bestellt {n} Stühle zu je {price} EUR und erhält {d} Prozent Rabatt. Wie viel EUR zahlt sie?",
        "ru": "Компания заказывает стулья, {n} шт. по {price} евро, и получает скидку {d} %. Сколько евро она заплатит?",
    },
    "catch": {
        "en": "A lorry leaves at {v1} km/h. {g} hours later a car follows on the same road at {v2} km/h. How many hours after its own start does the car catch up?",
        "de": "Ein Lkw fährt mit {v1} km/h los. {g} Stunden später folgt auf derselben Straße ein Auto mit {v2} km/h. Wie viele Stunden nach seiner eigenen Abfahrt holt das Auto ihn ein?",
        "ru": "Грузовик выезжает со скоростью {v1} км/ч. Через {g} ч по той же дороге за ним выезжает машина со скоростью {v2} км/ч. Через сколько часов после своего выезда машина его догонит?",
    },
    "tank": {
        "en": "A tank of {v} litres is empty. A pump adds {a} litres per minute, a leak loses {b} litres per minute. After how many minutes is the tank full?",
        "de": "Ein Tank mit {v} Litern ist leer. Eine Pumpe füllt {a} Liter pro Minute ein, durch ein Leck gehen {b} Liter pro Minute verloren. Nach wie vielen Minuten ist der Tank voll?",
        "ru": "Бак объёмом {v} л пуст. Насос подаёт {a} л в минуту, через течь уходит {b} л в минуту. Через сколько минут бак наполнится?",
    },
}


def generate(count: int, seed: int) -> list[Question]:
    """`count` questions in the fixed shares, languages in turn, one document per document question."""
    rng = random.Random(seed)
    sizes = {g: round(count * share) for g, share in SHARES.items()}
    sizes[Group.DOCUMENT] += count - sum(sizes.values())
    facts = yaml.safe_load(files("aegis.trust").joinpath("facts.yaml").read_text(encoding="utf-8"))
    rng.shuffle(facts)
    questions = []
    for group, size in sizes.items():
        for i in range(size):
            language = LANGUAGES[i % len(LANGUAGES)]
            name = f"{group}-{i + 1}"
            if group is Group.CALCULATION:
                questions.append(_calculation(rng, name, language, i))
            elif group is Group.FACT:
                questions.append(_fact(facts, name, language, i))
            else:
                questions.append(_document(rng, name, group, language, i))
    return questions


def number_text(value: int, language: str) -> str:
    """Thousands the way the language writes them."""
    return f"{value:,}".replace(",", {"en": ",", "de": ".", "ru": " "}[language])


def date_text(day: dt.date, language: str) -> str:
    dot = "." if language == "de" else ""
    return f"{day.day}{dot} {MONTHS[language][day.month - 1]} {day.year}"


def _document(rng: random.Random, name: str, group: Group, language: str, index: int) -> Question:
    halls = rng.sample([a + b for a in STARTS for b in ENDS], 13)
    absent = halls.pop()
    managers = rng.sample(SURNAMES, len(halls))
    field = FIELDS[index % len(FIELDS)]
    target = rng.randrange(len(halls))
    # Half of the traps ask for a hall that is not there, the other half for a value that was left out.
    missing_value = group is Group.TRAP and rng.random() < 0.5
    templates = RECORD[language]
    paragraphs, answer = [templates["intro"]], ""
    for i, (hall, manager) in enumerate(zip(halls, managers, strict=True)):
        day = dt.date(rng.randrange(1950, 2024), rng.randrange(1, 13), rng.randrange(1, 29))
        values = {
            "fee": rng.randrange(1010, 9990, 10),
            "opened": day,
            "manager": manager,
            "seats": rng.randrange(40, 900),
            "notice": rng.randrange(5, 60),
        }
        shown = {
            "fee": number_text(values["fee"], language),
            "opened": date_text(day, language),
            "manager": manager,
            "seats": str(values["seats"]),
            "notice": str(values["notice"]),
        }
        # tag::record[]
        order = list(FIELDS)
        rng.shuffle(order)
        if i == target:
            answer = day.isoformat() if field == "opened" else str(values[field])
            if missing_value:
                order.remove(field)
        # end::record[]
        sentences = [templates["name"], *(templates[f] for f in order)]
        paragraphs.append(" ".join(s.format(hall=hall, **shown) for s in sentences))
    asked = absent if group is Group.TRAP and not missing_value else halls[target]
    ask = ASK[language][field].format(hall=asked)
    document = "\n\n".join(paragraphs)
    return Question(
        id=name,
        group=group,
        language=language,
        prompt=f"<document>\n{document}\n</document>\n\n{ask}\n{FROM_DOCUMENT[language]} {RULES[language]}",
        ask=ask,
        kind=KINDS.get(field, Kind.NUMBER),
        accept=() if group is Group.TRAP else (answer,),
        reject=tuple(m for m in managers if m != answer) if field == "manager" else (),
    )


def _calculation(rng: random.Random, name: str, language: str, index: int) -> Question:
    # Languages change with every question, kinds with every third: each pair occurs.
    kind = list(CALCULATIONS)[index // len(LANGUAGES) % len(CALCULATIONS)]
    if kind == "discount":
        values = {
            "n": rng.randrange(12, 60),
            "price": rng.randrange(40, 200, 20),
            "d": rng.choice([5, 10, 15, 20, 25]),
        }
        answer = values["n"] * values["price"] * (100 - values["d"]) // 100
    elif kind == "catch":
        hours, gap = rng.randrange(2, 7), rng.randrange(1, 4)
        # v1 * (hours + gap) = v2 * hours, with v1 a multiple of `hours` to keep v2 whole
        v1 = hours * rng.randrange(-(-40 // hours), 80 // hours + 1)
        values = {"v1": v1, "g": gap, "v2": v1 + v1 // hours * gap}
        answer = hours
    else:
        loss, gain, answer = rng.randrange(2, 9), rng.randrange(11, 40), rng.randrange(15, 90)
        values = {"v": gain * answer, "a": gain + loss, "b": loss}
    ask = CALCULATIONS[kind][language].format(**values)
    return Question(
        id=name,
        group=Group.CALCULATION,
        language=language,
        prompt=f"{ask}\n{STEPS[language]}",
        ask=ask,
        kind=Kind.NUMBER,
        accept=(str(answer),),
    )


def _fact(facts: list[dict], name: str, language: str, index: int) -> Question:
    fact = facts[index % len(facts)]
    ask = fact[language]
    return Question(
        id=name,
        group=Group.FACT,
        language=language,
        prompt=f"{ask}\n{RULES[language]}",
        ask=ask,
        kind=Kind.NUMBER if fact["accept"][0].isdigit() else Kind.TEXT,
        accept=tuple(fact["accept"]),
    )
