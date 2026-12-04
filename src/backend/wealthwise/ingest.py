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
    """Normalize column names and remove currency suffixes."""
    s = re.sub(r"\(.*?\)", "", str(v)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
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
    """Find the transaction header row, even when metadata rows exist."""

    for i in range(min(len(raw), 40)):
        row = {_clean_header(v) for v in raw.iloc[i].tolist()}

        has_date = bool(row & _DATE_ALIASES)
        has_amount = bool(row & _AMOUNT_ALIASES)
        has_description = bool(row & set(_ALIASES["description"]))

        if has_date and has_amount and has_description:
            headers = [_clean_header(v) for v in raw.iloc[i].tolist()]

            body = raw.iloc[i + 1:].copy()
            body.columns = headers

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
    "uber": "Transportation",
