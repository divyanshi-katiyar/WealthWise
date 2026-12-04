import re
import pandas as pd
from src.backend.wealthwise.analysis import categorize_transaction
from src.backend.wealthwise.privacy import redact

CURRENCY_SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£",
                    "JPY": "¥", "AUD": "A$", "CAD": "C$", "SGD": "S$", "AED": "د.إ"}

def detect_currency(raw: pd.DataFrame) -> str:
    """Find the statement currency (e.g. 'Currency : INR') in the preamble.
    Defaults to USD when absent (keeps the built-in sample data in $)."""
    text = " ".join(str(v) for v in raw.to_numpy().ravel() if pd.notna(v))
    m = re.search(r"currency\s*[:\-]?\s*([A-Za-z]{3})", text, re.IGNORECASE)
    if m and m.group(1).upper() in CURRENCY_SYMBOLS:
        return m.group(1).upper()
    return "USD"

# Real bank statements name columns many ways. Map each field to its aliases.
_ALIASES = {
    "date": ("date", "transaction date", "txn date", "tran date", "value date",
             "posting date", "trans date", "date of transaction"),
    "description": ("description", "narration", "particulars", "details",
                    "remarks", "transaction details", "payee", "transaction remarks"),
    "amount": ("amount", "amt", "transaction amount", "txn amount"),
    "debit": ("debit", "debit amount", "withdrawal", "withdrawal amt",
              "withdrawal amt.", "withdrawal amount", "dr", "paid out"),
    "credit": ("credit", "credit amount", "deposit", "deposit amt",
               "deposit amt.", "deposit amount", "cr", "paid in"),
    "category": ("category", "type"),
}

def _pick(cols: dict, field: str):
    """Return the actual column name for a field, matching known aliases."""
    for alias in _ALIASES[field]:
        if alias in cols:
            return cols[alias]
    return None

def _money(series: pd.Series) -> pd.Series:
    """Parse a money column: strip currency symbols, commas, spaces, blanks."""
    cleaned = series.astype(str).str.replace(r"[^\d.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")

_KNOWN_HEADERS = {a for aliases in _ALIASES.values() for a in aliases}

def _clean_header(v) -> str:
    """Lower-case a header cell and drop unit suffixes: 'Debit (USD)' -> 'debit'."""
    s = re.sub(r"\(.*?\)", "", str(v)).lower()
    return re.sub(r"\s+", " ", s).strip()

def read_statement_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Read a CSV with a ragged preamble into a rectangular all-string frame.

    pd.read_csv(header=None) fixes the column count from the FIRST line, so a
    1-column title line followed by 2-column info rows raises ParserError.
    The csv module has no such limit; we pad every row to the widest one.
    """
    import csv, io
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("cp1252")
    rows = list(csv.reader(io.StringIO(text)))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)

_DATE_ALIASES = set(_ALIASES["date"])
_AMOUNT_ALIASES = set(_ALIASES["amount"]) | set(_ALIASES["debit"]) | set(_ALIASES["credit"])

def strip_preamble(raw: pd.DataFrame) -> pd.DataFrame | None:
    """Find the real header row: it must contain a known date column name
    plus a known amount/debit/credit column name (Txn Date, Debit Amount,
    Withdrawal Amount (INR), Dr/Cr ...). Everything above it is preamble."""
    for i in range(min(len(raw), 40)):
        row = {_clean_header(v) for v in raw.iloc[i].tolist()}
        if row & _DATE_ALIASES and row & _AMOUNT_ALIASES:
            body = raw.iloc[i + 1:].copy()
            body.columns = [str(v).strip() for v in raw.iloc[i].tolist()]
            return body.reset_index(drop=True)
    return None

def _parse_dates(series: pd.Series) -> pd.Series:
    """ISO (YYYY-MM-DD) dates are parsed as-is; everything else is day-first.
    dayfirst=True alone corrupts ISO dates (2026-11-01 -> 11 Jan)."""
    s = series.astype(str).str.strip()
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    other = pd.to_datetime(s.where(iso.isna()), errors="coerce", dayfirst=True)
    return iso.fillna(other)

def normalize(df: pd.DataFrame) -> pd.DataFrame | None:
    """Map a real bank-statement CSV to Date/Description/Amount(/Category).

    Handles aliased column names, separate debit/credit columns, day-first
    dates, and comma-formatted amounts. Returns None if date+description plus
    some amount column are missing.
    """
    if df is None:
        return None
    cols = {_clean_header(c): c for c in df.columns}
    date_c, desc_c = _pick(cols, "date"), _pick(cols, "description")
    amt_c = _pick(cols, "amount")
    deb_c, cred_c = _pick(cols, "debit"), _pick(cols, "credit")
    if date_c is None or desc_c is None or not (amt_c or deb_c or cred_c):
        return None

    if amt_c:
        amount = _money(df[amt_c])
    else:
        # Debit/credit split: debit -> money out (negative), credit -> in.
        debit = _money(df[deb_c]).fillna(0) if deb_c else 0
        credit = _money(df[cred_c]).fillna(0) if cred_c else 0
        amount = credit - debit

    out = pd.DataFrame({
        # ISO dates as-is; other formats day-first (most non-US banks: DD/MM/YYYY).
        "Date": _parse_dates(df[date_c]),
        "Description": df[desc_c].astype(str).str.strip(),
        "Amount": amount,
    })
    out["Merchant"] = out["Description"].map(_merchant)
    cat_c = _pick(cols, "category")
    if cat_c:
        out["Category"] = df[cat_c].astype(str)
    out = out.dropna(subset=["Date", "Amount"]).reset_index(drop=True)
    if "Category" not in out.columns:
        out["Category"] = _auto_categorize(out)
    return out

def _merchant(desc: str) -> str:
    """Pull the payee/merchant out of a raw bank narration.

    Indian UPI/IMPS strings look like
    'WDL TFR UPI/DR/1234567890/MerchantName/BANK/handle/...': the party name
    is the segment right after the long numeric reference. Falls back to the
    cleaned head of the description for non-UPI rows (mandates, charges, etc.).
    """
    parts = [p.strip() for p in str(desc).split("/")]
    for i, p in enumerate(parts[:-1]):
        if re.fullmatch(r"\d{6,}", p) and parts[i + 1]:
            return parts[i + 1]
    cleaned = re.sub(r"\b\d{6,}\b", "", str(desc)).strip()
    cleaned = re.sub(r"\bAT \d+ \w+$", "", cleaned).strip()
    return (cleaned or str(desc))[:40]

# Free keyword map for common Indian merchants -> category. Avoids an LLM call
# for the bulk of UPI spend; only unknown merchants fall through to the model.
_MERCHANT_KEYWORDS = {
    "blinkit": "Groceries", "zepto": "Groceries", "bigbasket": "Groceries",
    "dmart": "Groceries", "jiomart": "Groceries", "instamart": "Groceries",
    "grofers": "Groceries", "swiggy": "Dining", "zomato": "Dining",
    "domino": "Dining", "mcdonald": "Dining", "kfc": "Dining", "cafe": "Dining",
    "restaurant": "Dining", "eatclub": "Dining", "rapido": "Transportation",
    "uber": "Transportation", "ola": "Transportation", "irctc": "Transportation",
    "redbus": "Transportation", "makemytr": "Transportation",
    "goibibo": "Transportation", "ixigo": "Transportation",
    "indrive": "Transportation", "petrol": "Transportation",
    "fuel": "Transportation", "hpcl": "Transportation", "iocl": "Transportation",
    "bpcl": "Transportation", "metro": "Transportation",
    "hotstar": "Entertainment", "netflix": "Entertainment",
    "spotify": "Entertainment", "prime": "Entertainment",
    "bookmyshow": "Entertainment", "pvr": "Entertainment", "inox": "Entertainment",
    "youtube": "Entertainment", "amazon": "Shopping", "flipkart": "Shopping",
    "myntra": "Shopping", "ajio": "Shopping", "meesho": "Shopping",
    "nykaa": "Shopping", "snapdeal": "Shopping", "tatacliq": "Shopping",
    "recharge": "Utilities", "jio": "Utilities", "airtel": "Utilities",
    "vodafone": "Utilities", "electricity": "Utilities", "broadband": "Utilities",
    "cred": "Utilities", "tatapower": "Utilities", "bescom": "Utilities",
    "pharmacy": "Healthcare", "apollo": "Healthcare", "pharmeasy": "Healthcare",
    "1mg": "Healthcare", "netmeds": "Healthcare", "hospital": "Healthcare",
    "clinic": "Healthcare", "medical": "Healthcare", "udemy": "Education",
    "coursera": "Education", "byju": "Education", "unacademy": "Education",
}

_MERCHANT_KEYWORDS.update({
    # Housing
    "rent": "Housing", "apartment": "Housing", "landlord": "Housing",
    "society maintenance": "Housing", "property": "Housing",
    # Groceries
    "reliance smart": "Groceries", "smart bazaar": "Groceries",
    "supermarket": "Groceries", "kirana": "Groceries", "more retail": "Groceries",
    "grocery": "Groceries", "vegetable": "Groceries",
    # Dining
    "barbeque": "Dining", "pizza": "Dining", "burger": "Dining",
    "bakery": "Dining", "starbucks": "Dining", "chaayos": "Dining",
    "haldiram": "Dining", "food": "Dining",
    # Shopping
    "home centre": "Shopping", "croma": "Shopping", "reliance digital": "Shopping",
    "electronics": "Shopping", "ikea": "Shopping", "decathlon": "Shopping",
    "lifestyle": "Shopping", "pantaloons": "Shopping", "westside": "Shopping",
    "trends": "Shopping", "shopping": "Shopping",
    # Utilities
    "water bill": "Utilities", "municipal": "Utilities", "gas bill": "Utilities",
    "bsnl": "Utilities", "bill payment": "Utilities", "bbps": "Utilities",
    # Healthcare
    "cult": "Healthcare", "gym": "Healthcare", "fitness": "Healthcare",
    "health insurance": "Healthcare", "diagnostic": "Healthcare", "dental": "Healthcare",
    # Education
    "tuition": "Education", "school": "Education", "college": "Education",
    "course": "Education", "book": "Education",
})
# Longest keywords first so "reliance smart" beats a shorter overlapping match.
_KEYWORD_ORDER = sorted(_MERCHANT_KEYWORDS, key=len, reverse=True)

def _keyword_category(text: str) -> str | None:
    """Match keywords on word boundaries. Short keywords (<=4 letters) must be
    whole words so 'cred' doesn't match 'CREDIT' and 'ola' doesn't match
    'kolkata'; longer ones match as a word prefix ('domino' -> 'dominos')."""
    s = str(text).lower()
    for kw in _KEYWORD_ORDER:
        tail = r"(?![a-z0-9])" if len(kw) <= 4 else ""
        if re.search(r"(?<![a-z0-9])" + re.escape(kw) + tail, s):
            return _MERCHANT_KEYWORDS[kw]
    return None

_REFUND_RE = re.compile(r"refund|reversal|chargeback", re.IGNORECASE)

def _rule_category(desc: str, merchant: str, amt: float) -> str | None:
    """Free, offline rules. Money coming in is Income unless it is a refund,
    in which case it takes the category of the merchant that refunded it."""
    if amt > 0 and not _REFUND_RE.search(desc):
        return "Income"
    return _keyword_category(merchant) or _keyword_category(desc)

def _auto_categorize(df: pd.DataFrame) -> list[str]:
    """Rules first (free, works with no API key or quota). Only transactions the
    rules can't place go to the LLM (deduped, capped at 50); if the LLM is
    unavailable they fall back to Transfers (debits) / Income (credits)."""
    base = [_rule_category(d, m, a)
            for d, m, a in zip(df["Description"], df["Merchant"], df["Amount"])]

    todo = sorted({m for m, c in zip(df["Merchant"], base) if c is None})
    mapping: dict[str, str] = {}
    if 0 < len(todo) <= 50:  # bound LLM calls regardless of statement size
        for m in todo:
            amt = float(df.loc[df.Merchant == m, "Amount"].iloc[0])
            try:
                mapping[m] = categorize_transaction(redact(m), amt).category
            except Exception:  # noqa: BLE001 - offline/quota -> fallback below
                pass

    out = []
    for m, amt, c in zip(df["Merchant"], df["Amount"], base):
        c = c or mapping.get(m)
        if c is None:
            c = "Income" if amt > 0 else "Transfers"
        out.append(c)
    return out
