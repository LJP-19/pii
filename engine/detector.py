"""
engine/detector.py
==================
PII detection pipeline.

Extracts named entities (spaCy NER) and regex-matched identifiers from
plain text and returns a list of PIIHit objects that describe every
detected item, its character span in the source text, and its pseudonym.

Nothing in this module touches the filesystem, the UI, or any Qt object.
"""

import re
import string
from dataclasses import dataclass

import usaddress

from engine.models import get_nlp
from engine.registry import EntityRegistry


# ─────────────────────────────────────────────
#  COMPILED REGEX PATTERNS
# ─────────────────────────────────────────────

PATTERNS = {
    # SSN: 123-45-6789 (hyphen or en-dash)
    "SSN": re.compile(r'\b(\d{3}[-–]\d{2}[-–]\d{4})\b'),
    # EIN: 90-7463343
    "EIN": re.compile(r'\b(\d{2}-\d{7})\b'),
    # PHONE: handles all common US formats including:
    #   (555) 876-7890          standard
    #   +1 (917) 623-8961       international with country code
    #   +19176                  partial prefix stored as separate PDF text object
    #   555-876-7890            plain hyphenated
    #   +12025551234            10-digit after +1
    "PHONE": re.compile(
        r'(?:'
        r'\+1\d{10}'                                          # +12025551234
        r'|\+1[\s\-.]?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}'  # +1 (202) 555-1234
        r'|\+\d{5,15}'                                        # +19176... (PDF split token)
        r'|\(?\d{3}\)?[\s.\-–]\d{3}[\s.\-–]\d{4}'           # (555) 876-7890
        r'|\d{3}[\s.\-–]\d{3}[\s.\-–]\d{4}'                 # 555-876-7890
        r')'
    ),
    "EMAIL": re.compile(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}'),
    "DOB":   re.compile(
        r'\b((?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])[/\-]'
        r'(?:19[2-9]\d|20[012]\d))\b'
    ),
    "ACCOUNT": re.compile(
        r'\b(?:account|acct|acct\.|a/c|routing)[^\d]{0,10}(\d{6,17})\b',
        re.IGNORECASE,
    ),
    # CAF number: digits followed by letter(s), e.g. "706R", "0 73R"
    "CAF": re.compile(r'\b(\d[\d\s]{0,4}[A-Z]{1,2}R)\b'),
    # PTIN: P followed by 8 digits e.g. "P00123456", "P01"
    "PTIN": re.compile(r'\b(P0\d[\d]{0,6})\b'),
}

US_STATE_ABBRS = {
    'AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN',
    'IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV',
    'NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN',
    'TX','UT','VT','VA','WA','WV','WI','WY','DC',
}

# Words that spaCy frequently mis-tags as PERSON entities on tax forms.
_FP_WORDS = {
    # Calendar
    "birth","death","date","january","february","march","april","may","june",
    "july","august","september","october","november","december",
    "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    # IRS / tax form keywords
    "tax","income","trust","estate","social","security","account",
    "primary","spouse","taxpayer","schedule","california","return",
    "federal","state","form","total","gross","net","page","part","see",
    "and","the","of","or","at","in","on","to","for","with","from",
    # Tax-specific jargon
    "unallowed","input","nonpassive","nonrefundable","itemized","itemize",
    "enclose","column","designee","box","line","worksheet","statement",
    "child","se","rd","unit","niles","st","ave","blvd","dr",
    # Street/address words
    "alvarado","pleasant","redwood","union","fremont","hayward",
    "oakland","berkeley","san","los","las","santa","el","la",
    "wages","salary","deduction","credit","refund","payment",
    "adjusted","qualified","taxable","standard","alternative","minimum",
    "foreign","domestic","passive","active","rental","royalty","dividend",
    "interest","capital","gain","loss","basis","carryover","carryforward",
    "limitation","reconciliation","summary","instructions","information",
    "amendment","extension","estimated","withholding","contribution",
    "distribution","pension","annuity","partnership","corporation","entity",
    "activity","property","asset","depreciation","amortization","section",
    "code","regulation","notice","publication","revenue","service","board",
    "authority","department","internal","franchise","signed","attached",
    "amount","balance","excess","allowed","disallowed","suspended",
    # Form labels
    "civil","king","emp","payroll","excise","gift","filing","status",
    "exempt","exemption","dependent","beneficiary","fiduciary","grantor",
    "ordinary","qualified","supplemental","miscellaneous","additional",
    "head","household","married","single","widow","widower","surviving",
    "nonresident","resident","alien","citizen","individual","person",
    "employee","employer","payer","recipient","vendor","contractor",
    "business","trade","profession","occupation","title","position",
    "type","kind","class","category","description","detail","item",
    "number","no","yes","na","n/a","other","none","various","multiple",
    "first","last","middle","suffix","prefix","name","address","city",
    "county","country","zip","postal","phone","fax","email","web",
    "check","here","sign","print","date","copy","original","amended",
    "paid","due","owed","penalty","interest","fee","charge","cost",
    "gross","net","total","subtotal","difference","excess","shortage",
    "current","prior","previous","next","following","above","below",
    # Job titles — should NOT be redacted
    "managing","member","manager","director","officer","president",
    "secretary","treasurer","partner","principal","owner","sole",
    "executive","chairman","vice","general","limited","registered",
    "authorized","appointed","designated","representative","agent",
    # IRS form boilerplate words that contain names in fixed phrases
    "completed","returned","incomplete","blank","allen","tammy",
    "signed","submitting","authorization","information","will","not",
    "completed","signed","returned","blank","incomplete",
}

_ST = (
    r'Boulevard|Avenue|Terrace|Parkway|Highway|Circle|Street|Drive|Court|'
    r'Place|Lane|Road|Trail|Blvd\.?|Ave\.?|Pkwy|Terr\.?|Hwy|Cir\.?|'
    r'St\.?|Dr\.?|Ct\.?|Pl\.?|Ln\.?|Rd\.?|Trl\.?|Way'
)
_STATES_PAT = '|'.join(sorted(US_STATE_ABBRS, key=len, reverse=True))

_ADDR_RE = re.compile(
    r'\b(\d{1,6}'
    r'[ \t]+(?:[A-Za-z]+[ \t]+){1,4}'
    r'(?:' + _ST + r')'
    r'(?:[ \t]+(?:Apt|Suite|Ste|Unit|#)[ \t]*[\w-]+)?'
    r'(?:[,\n \t]+[A-Za-z]+(?:[ \t]+[A-Za-z]+){0,3})?'
    r'(?:[,\n \t]+(?:' + _STATES_PAT + r'))?'
    r'(?:[,\n \t]+\d{5}(?:-\d{4})?)?'
    r')',
    re.MULTILINE | re.IGNORECASE,
)

# All-caps LAST, FIRST pattern e.g. "SMITH, JOHN"
_LASTFIRST_CAPS = re.compile(r"([A-Z]{2,}),\s*([A-Z]{2,})")

# IRS form boilerplate lines — names inside these should NOT be redacted
# The form prints e.g. "IF NOT COMPLETED, SIGNED, AND Allen , Tammy"
_BOILERPLATE_PATTERNS = [
    re.compile(r'IF NOT COMPLETED.*?WILL BE RETURNED', re.IGNORECASE | re.DOTALL),
    re.compile(r"DON'T SIGN.*?INCOMPLETE", re.IGNORECASE | re.DOTALL),
]

_BAD_CHARS = set(string.punctuation) - {'-'}


# ─────────────────────────────────────────────
#  DATA MODEL
# ─────────────────────────────────────────────

@dataclass
class PIIHit:
    """One detected PII item within a page's text."""
    start     : int
    end       : int
    pii_type  : str
    original  : str
    pseudonym : str  = ""
    skipped   : bool = False
    file      : str  = ""
    page      : int  = 0
    confidence: str  = "high"


# ─────────────────────────────────────────────
#  VALIDATION HELPERS
# ─────────────────────────────────────────────

def _is_valid_name_token(token: str) -> bool:
    t = token.strip()
    if not t or not t[0].isalpha():
        return False
    if any(c.isdigit() for c in t):
        return False
    if any(c in _BAD_CHARS for c in t):
        return False
    if t.lower() in _FP_WORDS:
        return False
    if len(t) <= 2:
        return False
    if t.isupper() and len(t) > 4 and t.lower() in _FP_WORDS:
        return False
    return True


def _clean_person_entity(raw: str) -> str:
    words = raw.strip().split()
    while words and words[-1].lower() in _FP_WORDS:
        words = words[:-1]
    return " ".join(words) if words else raw.strip()


def _in_boilerplate(start: int, end: int, text: str) -> bool:
    """Return True if the span falls inside known IRS form boilerplate."""
    for pat in _BOILERPLATE_PATTERNS:
        for m in pat.finditer(text):
            if m.start() <= start and end <= m.end():
                return True
    return False


# ─────────────────────────────────────────────
#  MAIN DETECTION FUNCTION
# ─────────────────────────────────────────────

def detect_pii(
    text: str,
    registry: EntityRegistry,
    fname: str = "",
    page: int = 0,
) -> list[PIIHit]:

    hits: list[PIIHit] = []
    occupied: list[tuple[int, int]] = []

    def overlaps(s, e):
        return any(not (e <= a or s >= b) for a, b in occupied)

    def add(s, e, ptype, orig, pseudo, confidence="high"):
        if not overlaps(s, e) and not _in_boilerplate(s, e, text):
            hits.append(PIIHit(s, e, ptype, orig, pseudo,
                               file=fname, page=page, confidence=confidence))
            occupied.append((s, e))

    # ── Regex passes ──────────────────────────────────────────────────────

    for m in PATTERNS["SSN"].finditer(text):
        add(m.start(), m.end(), "SSN", m.group(1),
            registry.pseudonym_for_ssn(m.group(1)))

    for m in PATTERNS["EIN"].finditer(text):
        if not overlaps(m.start(), m.end()):
            add(m.start(), m.end(), "EIN", m.group(1),
                registry.pseudonym_for_ein(m.group(1)))

    for m in PATTERNS["EMAIL"].finditer(text):
        add(m.start(), m.end(), "EMAIL", m.group(0),
            registry.pseudonym_for_email(m.group(0)))

    for m in PATTERNS["PHONE"].finditer(text):
        raw = m.group(0).strip()
        # Require at least 10 digits
        if len(re.sub(r'\D', '', raw)) >= 10:
            add(m.start(), m.start() + len(raw), "PHONE", raw,
                registry.pseudonym_for_phone(raw))

    for m in PATTERNS["DOB"].finditer(text):
        add(m.start(), m.end(), "DOB", m.group(1),
            registry.pseudonym_for_dob(m.group(1)))

    for m in PATTERNS["ACCOUNT"].finditer(text):
        raw = m.group(1)
        ds  = m.start() + m.group(0).index(raw)
        add(ds, ds + len(raw), "ACCOUNT", raw,
            registry.pseudonym_for_account(raw))

    # CAF numbers (e.g. "706R", "0 73R")
    for m in PATTERNS["CAF"].finditer(text):
        raw = m.group(1)
        add(m.start(), m.end(), "ACCOUNT", raw,
            registry.pseudonym_for_account(re.sub(r'\s', '', raw)))

    # PTIN numbers (e.g. "P00123456")
    for m in PATTERNS["PTIN"].finditer(text):
        raw = m.group(1)
        add(m.start(), m.end(), "ACCOUNT", raw,
            registry.pseudonym_for_account(raw))

    # ── Pre-pass: ALL-CAPS LAST, FIRST ────────────────────────────────────

    for m in _LASTFIRST_CAPS.finditer(text):
        last_raw, first_raw = m.group(1), m.group(2)
        if last_raw.lower() in _FP_WORDS or first_raw.lower() in _FP_WORDS:
            continue
        if _in_boilerplate(m.start(), m.end(), text):
            continue
        f, l = registry.pseudonym_for_name(first_raw.title(), last_raw.title())
        add(m.start(), m.end(), "PERSON", m.group(0), f"{f} {l}", "high")

    # ── NER pass ──────────────────────────────────────────────────────────

    normalized = re.sub(r"[ \t]{2,}", " ", text)
    doc = get_nlp()(normalized)

    def _flex_pat(name_clean: str) -> re.Pattern:
        parts = name_clean.strip().split()
        return re.compile(
            r"(?<![A-Za-z])" +
            r"[ \t]{1,15}".join(re.escape(p) for p in parts) +
            r"(?![A-Za-z])",
            re.IGNORECASE,
        )

    seen_names: set[str] = set()
    name_queue: list[tuple[str, str, str]] = []

    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        raw_name  = _clean_person_entity(ent.text)
        name_norm = " ".join(raw_name.split())
        if not name_norm or name_norm.lower() in _FP_WORDS:
            continue
        if not name_norm[0].isalpha():
            continue
        tokens = [t for t in name_norm.split() if _is_valid_name_token(t)]
        if not tokens:
            continue
        real_name_tokens = [
            t for t in tokens
            if len(t) >= 2 and t[0].isupper() and not any(c.isdigit() for c in t)
        ]
        if not real_name_tokens:
            continue
        if len(real_name_tokens) < 2 and len(real_name_tokens[0]) < 4:
            continue
        name_norm = " ".join(tokens)
        conf = "high" if len(tokens) >= 2 else "low"
        if name_norm not in seen_names:
            seen_names.add(name_norm)
            name_queue.append((name_norm, conf, ent.text))

    # Expand fused entities
    expanded_queue: list[tuple[str, str, str]] = []
    for name_norm, conf, ent_text in name_queue:
        tokens = name_norm.split()
        if len(tokens) == 4:
            expanded_queue.extend([
                (f"{tokens[0]} {tokens[1]}", "high", f"{tokens[0]} {tokens[1]}"),
                (f"{tokens[2]} {tokens[3]}", "high", f"{tokens[2]} {tokens[3]}"),
            ])
        elif len(tokens) == 6:
            expanded_queue.extend([
                (f"{tokens[0]} {tokens[1]}", "high", f"{tokens[0]} {tokens[1]}"),
                (f"{tokens[2]} {tokens[3]}", "high", f"{tokens[2]} {tokens[3]}"),
                (f"{tokens[4]} {tokens[5]}", "high", f"{tokens[4]} {tokens[5]}"),
            ])
        else:
            expanded_queue.append((name_norm, conf, ent_text))

    seen_exp: set[str] = set()
    name_queue = []
    for item in expanded_queue:
        if item[0] not in seen_exp:
            seen_exp.add(item[0])
            name_queue.append(item)

    name_queue.sort(key=lambda x: len(x[0].split()), reverse=True)

    for name_norm, conf, ent_text in name_queue:
        tokens = name_norm.split()
        if len(tokens) >= 2:
            f, l = registry.pseudonym_for_name(tokens[0], " ".join(tokens[1:]))
            pseudo = f"{f} {l}"
        else:
            pseudo = registry.pseudonym_for_single_name(tokens[0])

        matches = list(_flex_pat(name_norm).finditer(text))
        if matches:
            for m in matches:
                if not _in_boilerplate(m.start(), m.end(), text):
                    add(m.start(), m.end(), "PERSON", m.group(0), pseudo, conf)
        else:
            for m2 in _flex_pat(name_norm).finditer(normalized):
                if not overlaps(m2.start(), m2.end()):
                    if not _in_boilerplate(m2.start(), m2.end(), text):
                        add(m2.start(), m2.end(), "PERSON", ent_text, pseudo, conf)

        if len(tokens) >= 2:
            first_tok = tokens[0]
            last_tok  = " ".join(tokens[1:])
            if first_tok.title() not in registry.firstnames:
                registry.firstnames[first_tok.title()] = f
            if last_tok.title() not in registry.lastnames:
                registry.lastnames[last_tok.title()] = l

    # ── Address pass ──────────────────────────────────────────────────────

    for m in _ADDR_RE.finditer(text):
        raw = m.group(1).strip()
        s, e = m.start(1), m.end(1)
        if overlaps(s, e):
            continue
        try:
            parsed, _ = usaddress.tag(raw)
            state = parsed.get("StateName", "")
            if not state:
                for abbr in US_STATE_ABBRS:
                    if re.search(r'\b' + abbr + r'\b', raw):
                        state = abbr
                        break
            if state or len(raw) > 15:
                add(s, e, "ADDRESS", raw,
                    registry.pseudonym_for_address(raw, state or "CA"))
        except Exception:
            pass

    hits.sort(key=lambda h: h.start)
    return hits


# ─────────────────────────────────────────────
#  TEXT REPLACEMENT (OCR path)
# ─────────────────────────────────────────────

def apply_replacements(text: str, hits: list[PIIHit]) -> str:
    result, prev = [], 0
    for h in sorted(hits, key=lambda x: x.start):
        if h.skipped:
            result.append(text[prev:h.end])
        else:
            result.append(text[prev:h.start])
            result.append(h.pseudonym)
        prev = h.end
    result.append(text[prev:])
    return "".join(result)
