"""Spell out numbers for Pocket TTS languages that cannot read digits.

The Spanish and German Pocket TTS checkpoints speak a digit run as invented
words or drop it, and the Pocket TTS project leaves text preprocessing to the
caller. `spell_numbers()` rewrites the number tokens of a sentence as words and
leaves every other character alone. English is not listed because that
checkpoint reads digits correctly; Farsi has its own frontend in
`persian_normalization.py`.

What a token is:

- an integer, with an optional minus sign at a token boundary ("-5", not "5-10")
- thousands groups written with dots or spaces ("1.234.567", "1 234 567"); a
  phone number written as complete groups of three is read the same way
- a decimal comma ("3,3"); the fraction is read as the language reads it
- a dot between digit runs that is not a thousands separator ("3.5", "1.2.3")
  is read as the word for "point" and each run is read on its own

Runs longer than MAX_NUMBER_DIGITS and runs with a leading zero are read one
digit at a time, as in the Persian module.

Not covered, on purpose: ordinals ("24." in a German date, "1.º"), currency
and unit symbols, times ("9:30"), dates with slashes, and agreement with the
following noun (Spanish "un euro", "veintiuna personas", "doscientas casas";
German "ein Euro"). Those numbers are read as plain cardinals.

To add a language, write its cardinal function and add a `_Speller` entry.
"""

import re
from dataclasses import dataclass
from typing import Callable

# Above this many digits a run is read one digit at a time (phone numbers,
# account numbers, timestamps). The cardinal functions cover every value below.
MAX_NUMBER_DIGITS = 12


# ---------------------------------------------------------------------------
# Spanish
# ---------------------------------------------------------------------------

_ES_UNDER_THIRTY = (
    ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
    + ["diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve"]
    + ["veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete"]
    + ["veintiocho", "veintinueve"]
)
_ES_TENS = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
_ES_HUNDREDS = ["", "ciento", "doscientos", "trescientos", "cuatrocientos"] + [
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
]


def _es_under_thousand(n: int, apocope: bool = False) -> str:
    """1..999. With `apocope`, a final "uno" is shortened as before "mil" and "millones"."""
    if n == 100:
        return "cien"
    parts = []
    if n >= 100:
        parts.append(_ES_HUNDREDS[n // 100])
        n %= 100
    if n >= 30:
        tens, unit = divmod(n, 10)
        parts.append(f"{_ES_TENS[tens]} y {_ES_UNDER_THIRTY[unit]}" if unit else _ES_TENS[tens])
    elif n:
        parts.append(_ES_UNDER_THIRTY[n])
    words = " ".join(parts)
    if apocope and words.endswith("veintiuno"):
        return words[: -len("uno")] + "ún"  # "veintiún mil"
    if apocope and words.endswith("uno"):
        return words[: -len("uno")] + "un"  # "treinta y un mil", "ciento un millones"
    return words


def _es_under_million(n: int, apocope: bool = False) -> str:
    thousands, rest = divmod(n, 1000)
    parts = []
    if thousands == 1:
        parts.append("mil")  # never "un mil"
    elif thousands:
        parts.append(_es_under_thousand(thousands, apocope=True) + " mil")
    if rest:
        parts.append(_es_under_thousand(rest, apocope))
    return " ".join(parts)


def _es_cardinal(n: int) -> str:
    """0 <= n < 10**12. Long scale: 10**9 is "mil millones"."""
    if n == 0:
        return "cero"
    millions, rest = divmod(n, 10**6)
    parts = []
    if millions == 1:
        parts.append("un millón")
    elif millions:
        parts.append(_es_under_million(millions, apocope=True) + " millones")
    if rest:
        parts.append(_es_under_million(rest))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# German
# ---------------------------------------------------------------------------

_DE_UNDER_TWENTY = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"] + [
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
]
_DE_TENS = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"]
_DE_SCALES = [(10**9, "eine Milliarde", "Milliarden"), (10**6, "eine Million", "Millionen")]
_DE_YEAR_CUE = re.compile(
    r"\b(?:Jahr|Jahre|Jahres|anno|Januar|Februar|März|April|Mai|Juni|Juli|August"
    r"|September|Oktober|November|Dezember)\s$",
    re.IGNORECASE,
)


def _de_under_hundred(n: int, one: str = "eins") -> str:
    """1..99. `one` is the form of a final 1: "eins" alone, "ein" inside a compound."""
    if n == 1:
        return one
    if n < 20:
        return _DE_UNDER_TWENTY[n]
    tens, unit = divmod(n, 10)
    if not unit:
        return _DE_TENS[tens]
    return f"{'ein' if unit == 1 else _DE_UNDER_TWENTY[unit]}und{_DE_TENS[tens]}"


def _de_under_thousand(n: int, one: str = "eins") -> str:
    hundreds, rest = divmod(n, 100)
    # "einhundert" and "eintausend", not the bare "hundert" and "tausend": both
    # are correct, and the full form is the one used inside larger compounds
    # ("zweitausendeinhundert") and when figures are read out exactly.
    words = f"{_de_under_hundred(hundreds, 'ein')}hundert" if hundreds else ""
    return words + (_de_under_hundred(rest, one) if rest else "")


def _de_cardinal(n: int) -> str:
    """0 <= n < 10**12."""
    if n == 0:
        return "null"
    parts = []
    for value, singular, plural in _DE_SCALES:
        count, n = divmod(n, value)
        if count == 1:
            parts.append(singular)
        elif count:
            parts.append(f"{_de_under_thousand(count)} {plural}")
    thousands, rest = divmod(n, 1000)
    if n:
        compound = f"{_de_under_thousand(thousands, 'ein')}tausend" if thousands else ""
        parts.append(compound + (_de_under_thousand(rest) if rest else ""))
    return " ".join(parts)


def _de_year(n: int, text: str, start: int) -> str | None:
    """A year from 1100 to 1999 as it is spoken ("neunzehnhundertneunundachtzig").

    Only right after "Jahr", "Jahre", "Jahres", "anno" or a month name, where a
    four-digit number is a year. Anywhere else it could be a quantity
    ("1500 Euro"), so it stays a cardinal.
    """
    if not 1100 <= n <= 1999 or not _DE_YEAR_CUE.search(text, max(0, start - 12), start):
        return None
    century, rest = divmod(n, 100)
    return f"{_de_under_hundred(century)}hundert" + (_de_under_hundred(rest) if rest else "")


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Speller:
    cardinal: Callable[[int], str]  # 0 <= n < 10**MAX_NUMBER_DIGITS
    digits: list[str]  # "0".."9" read one at a time
    minus: str
    comma: str
    point: str
    # A fraction of up to this many digits, without a leading zero, is read as
    # one number ("coma noventa y nueve"); otherwise digit by digit.
    fraction_cardinal_digits: int
    year: Callable[[int, str, int], str | None] | None = None


# Keys are Pocket TTS language names; "spanish_24l" resolves to "spanish".
_SPELLERS = {
    # Spanish reads a short fraction as a number ("veintitrés coma noventa y nueve").
    "spanish": _Speller(_es_cardinal, _ES_UNDER_THIRTY[:10], "menos", "coma", "punto", 2),
    # German reads the digits after the comma one by one ("drei Komma eins vier").
    "german": _Speller(_de_cardinal, _DE_UNDER_TWENTY[:10], "minus", "Komma", "Punkt", 0, _de_year),
}

_GROUP_SPACES = " \u00a0\u202f"  # space, no-break space, narrow no-break space
_NUMBER_RE = re.compile(
    # A sign belongs to a number at a token boundary, not to a range like 5-10.
    r"(?P<sign>(?<!\w)[−-])?"
    r"(?P<whole>"
    # Thousands groups with dots: "1.234.567". Not "192.168.1.1", "0.123" or "24.05.2024".
    r"(?<![0-9]\.)[1-9][0-9]{0,2}(?:\.[0-9]{3})+(?!\.?[0-9])"
    # Thousands groups with spaces: "1 234 567". Not part of "91 123 45 67".
    rf"|(?<![0-9][{_GROUP_SPACES}])[1-9][0-9]{{0,2}}(?:[{_GROUP_SPACES}][0-9]{{3}})+(?![{_GROUP_SPACES}]?[0-9])"
    r"|[0-9]+)"
    r"(?:,(?P<frac>[0-9]+))?"
    # A dot before another digit run that is not a thousands separator.
    r"(?P<point>\.(?=[0-9]))?"
)
# "1,2,3" is a list, not a decimal followed by a stray number.
_COMMA_LIST_RE = re.compile(r"[0-9]+(?:,[0-9]+){2,}")


def _digits_one_by_one(digits: str, speller: _Speller) -> str:
    return " ".join(speller.digits[int(d)] for d in digits)


def _whole_to_words(digits: str, speller: _Speller) -> str:
    # A leading zero marks a digit string that is spoken, not counted.
    if len(digits) > MAX_NUMBER_DIGITS or (digits.startswith("0") and len(digits) > 1):
        return _digits_one_by_one(digits, speller)
    return speller.cardinal(int(digits))


def _token_to_words(match: re.Match[str], speller: _Speller) -> str:
    whole, frac = match.group("whole"), match.group("frac")
    digits = re.sub(r"[^0-9]", "", whole)
    words = None
    if speller.year is not None and len(whole) == 4 and not (match.group("sign") or frac or match.group("point")):
        words = speller.year(int(digits), match.string, match.start())
    if words is None:
        words = _whole_to_words(digits, speller)
    if frac:
        as_number = len(frac) <= speller.fraction_cardinal_digits and not frac.startswith("0")
        words += f" {speller.comma} " + (
            speller.cardinal(int(frac)) if as_number else _digits_one_by_one(frac, speller)
        )
    if match.group("sign"):
        words = f"{speller.minus} {words}"
    if match.group("point"):
        words += f" {speller.point} "
    # Keep the words apart from letters glued to the digits ("A4", "20km").
    text = match.string
    if match.start() and text[match.start() - 1].isalpha():
        words = " " + words
    if match.end() < len(text) and text[match.end()].isalpha():
        words += " "
    return words


def number_to_words(n: int, language: str) -> str:
    """A non-negative integer in words; one digit at a time above MAX_NUMBER_DIGITS digits."""
    return _whole_to_words(str(n), _SPELLERS[language.partition("_")[0]])


def spell_numbers(text: str, language: str) -> str:
    """`text` with its numbers spelled out, for a Pocket TTS language name.

    Text for a language without an entry, and text without digits, is returned
    unchanged.
    """
    speller = _SPELLERS.get(language.partition("_")[0])
    if speller is None or not re.search(r"[0-9]", text):
        return text
    text = _COMMA_LIST_RE.sub(lambda match: match.group(0).replace(",", ", "), text)
    return _NUMBER_RE.sub(lambda match: _token_to_words(match, speller), text)
