"""Persian text front-end: makes raw text 'speakable' so the TTS reads it correctly.
Digits/dates/times/percent/units -> words, Arabic->Persian letters, ZWNJ fixes,
punctuation repair (the Persian TTS models were trained on punctuated text)."""
import re

ZWNJ = "\u200c"
_TRANS = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "أ": "ا", "إ": "ا", "ـ": None,
    **{c: str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}, **{c: str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")},
    "٫": ".", "٬": ",", "٪": "%", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "—": "-", "–": "-",
})

ONES = ["صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه"]
TEENS = ["ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده"]
TENS = ["", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
HUND = ["", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد"]
SCALES = ["", "هزار", "میلیون", "میلیارد", "تریلیون"]
DEC = ["", "دهم", "صدم", "هزارم", "ده‌هزارم", "صد‌هزارم", "میلیونیم"]
J_MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
G_MONTHS = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن", "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]
UNITS = {"km2": "کیلومتر مربع", "km²": "کیلومتر مربع", "m2": "متر مربع", "m²": "متر مربع",
         "m3": "متر مکعب", "m³": "متر مکعب", "km": "کیلومتر", "cm": "سانتی‌متر", "mm": "میلی‌متر",
         "kg": "کیلوگرم", "ha": "هکتار", "m": "متر", "g": "گرم", "t": "تن"}


def _below1000(n: int) -> str:
    parts = []
    h, r = divmod(n, 100)
    if h: parts.append(HUND[h])
    if r:
        if r < 10: parts.append(ONES[r])
        elif r < 20: parts.append(TEENS[r - 10])
        else:
            parts.append(TENS[r // 10])
            if r % 10: parts.append(ONES[r % 10])
    return " و ".join(parts)


def num_to_words(n: int) -> str:
    if n < 0: return "منفی " + num_to_words(-n)
    if n == 0: return "صفر"
    if n >= 10 ** 15: return " ".join(ONES[int(d)] for d in str(n))
    groups, i = [], 0
    while n:
        n, g = divmod(n, 1000)
        if g:
            if i == 0: groups.append(_below1000(g))
            elif i == 1 and g == 1: groups.append("هزار")
            else: groups.append(_below1000(g) + " " + SCALES[i])
        i += 1
    return " و ".join(reversed(groups))


def ordinal(n: int) -> str:
    w = num_to_words(n)
    if w.endswith("سه"): return w[:-2] + "سوم"
    if w.endswith("سی"): return w + "‌ام"
    return w + "م"


def _digits(s: str) -> str:
    return " ".join(ONES[int(d)] for d in s)


def _int_str(s: str) -> str:
    return _digits(s) if (len(s) > 1 and s[0] == "0") or len(s) > 15 else num_to_words(int(s))


def _int_repl(m):
    return _int_str(m.group(0))


def _dec_repl(m):
    ip, fp = m.group(1), m.group(2)
    if len(fp) <= 6 and fp.strip("0"):
        return f"{_int_str(ip)} و {num_to_words(int(fp))} {DEC[len(fp)]}"
    return f"{_int_str(ip)} ممیز {_digits(fp)}"


def _date_repl(m):
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31): return m.group(0)
    months = J_MONTHS if y < 1700 else G_MONTHS
    return f"{ordinal(d)} {months[mo - 1]} {num_to_words(y)}"


def _time_repl(m):
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 24 or mi > 59: return m.group(0)
    if mi == 0: return num_to_words(h)
    if mi == 30: return f"{num_to_words(h)} و نیم"
    return f"{num_to_words(h)} و {num_to_words(mi)} دقیقه"


def load_lexicon(path: str | None) -> dict:
    """Pronunciation overrides. Lines: word<TAB>replacement  (or word=replacement). '#' = comment."""
    lex = {}
    if path:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"): continue
            k, _, v = line.replace("=", "\t", 1).partition("\t") if "\t" not in line else line.partition("\t")
            if k.strip() and v.strip(): lex[k.strip()] = v.strip()
    return lex


def _clean_line(l: str, lexicon: dict | None) -> str:
    l = re.sub(r"^\s*([-*•#>]+)\s+", "", l)
    for k in sorted((lexicon or {}), key=len, reverse=True):
        l = re.sub(rf"(?<![\w{ZWNJ}]){re.escape(k)}(?![\w{ZWNJ}])", lexicon[k], l)
    l = re.sub(r"(?<=\d)[,،](?=\d{3}(?!\d))", "", l)                       # 1,234 -> 1234
    l = re.sub(r"(?<!\d)(\d{4})/(\d{1,2})/(\d{1,2})(?!\d)", _date_repl, l)
    l = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", _time_repl, l)
    l = re.sub(r"(?<=\d)\s?%", " درصد", l)
    l = re.sub(r"\$\s?(\d[\d.]*)", r"\1 دلار", l)
    l = re.sub(r"(?<=\d)\s?(km2|km²|m2|m²|m3|m³|km|cm|mm|kg|ha|m|g|t)(?![A-Za-z])",
               lambda m: " " + UNITS[m.group(1)], l)
    l = re.sub(r"(?<=\d)\s?-\s?(?=\d)", " تا ", l)                          # 5-10 -> 5 تا 10
    l = re.sub(r"(?<![\w\d])-(?=\d)", "منفی ", l)
    l = re.sub(r"(\d+)\.(\d+)", _dec_repl, l)
    l = re.sub(r"\d+", _int_repl, l)
    l = l.replace("&", " و ").replace("_", " ").replace("/", " ")
    l = re.sub(r"\.{2,}|…", "…", l)
    l = re.sub(r"[\(\)\[\]\{\}]", " ، ", l)
    l = re.sub(r"\s+-+\s+", " ، ", l).replace("-", " ")
    l = l.replace(",", "،").replace("?", "؟").replace(";", "؛").replace('"', "").replace("'", "")
    # ZWNJ conventions the models were trained with
    l = re.sub(r"(?<![\u0600-\u06FF])(ن?می)\s+(?=[\u0600-\u06FF])", rf"\1{ZWNJ}", l)
    l = re.sub(r"(?<=[\u0621-\u06CC])\s+(ها|های|هایی|هایم|هایت|هایش|هایمان|هایتان|هایشان)(?![\u0600-\u06FF])",
               rf"{ZWNJ}\1", l)
    # spacing / punctuation repair
    l = re.sub(r"\s+([،؛:.!؟…])", r"\1", l)
    l = re.sub(r"([،؛!؟…])(?=[^\s،؛.!؟…])", r"\1 ", l)
    l = re.sub(r"\.(?=[\u0600-\u06FF])", ". ", l)
    l = re.sub(r"،(\s*،)+", "،", l)
    l = re.sub(r"،\s*([.!؟…؛:])", r"\1", l)
    l = re.sub(r"\s{2,}", " ", l).strip(" ،")
    if l and l[-1] == "،": l = l[:-1] + "."
    if l and l[-1] not in ".!؟…:؛": l += "."
    return l


def normalize(text: str, lexicon: dict | None = None, wrapped: bool = False) -> str:
    """wrapped=True joins hard-wrapped lines (PDF copy/paste) into paragraphs."""
    t = text.replace("\r", "")
    t = re.sub(r"https?://\S+|www\.\S+", "", t)
    t = re.sub("[\u064B-\u065F\u0670]", "", t)
    t = t.translate(_TRANS)
    for ch in ("\u200f", "\u200e", "\ufeff"): t = t.replace(ch, "")
    t = t.replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    out = []
    for p in re.split(r"\n\s*\n", t):
        lines = [x.strip() for x in p.split("\n") if x.strip()]
        if wrapped and lines: lines = [" ".join(lines)]
        lines = [c for c in (_clean_line(x, lexicon) for x in lines) if re.search(r"\w", c)]
        if lines: out.append("\n".join(lines))
    return "\n\n".join(out)


def for_compare(text: str) -> str:
    """Canonical form used to compare ASR output with the intended text."""
    n = normalize(text).replace(ZWNJ, "")
    return re.sub(r"[\W_]+", "", n)
