"""
build_icici_symbol_map.py - Build cache/icici_symbol_map.json from ICICI Direct SecurityMaster.zip (v3.0.3)
- Standalone utility (zero local module imports).
- Reads cache/nifty100_cache.json (supports both dict and string constituent entries).
- Downloads official ICICI Direct SecurityMaster.zip and opens exact NSEScripMaster.txt (cash market).
- Matches NIFTY 100 constituents across ExchangeCode, Symbol, and ISINCode (preferring EQ series).
- Cleanly handles NaN/null cells (never emits literal "NAN" keys or values) and tracks ICICI code collisions.
- Writes cache/icici_symbol_map.json with strict CRLF (\r\n) line endings.
"""
import io
import json
import math
from pathlib import Path
import re
from typing import Any, SupportsFloat, SupportsIndex, cast
import zipfile

import pandas as _pd  # type: ignore[import-untyped]
import requests as _requests  # type: ignore[import-untyped]

pd: Any = _pd
requests: Any = _requests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
NIFTY100_CACHE = CACHE_DIR / "nifty100_cache.json"
OUT_JSON = CACHE_DIR / "icici_symbol_map.json"
SEC_MASTER_URL = "https://directlink.icicidirect.com/NewSecurityMaster/SecurityMaster.zip"


def _as_str_dict(val: object) -> dict[str, Any]:
    if isinstance(val, dict):
        return cast(dict[str, Any], val)
    return {}


def _extract_constituents(val: object) -> list[dict[str, Any]]:
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for item in cast(list[object], val):
        if isinstance(item, dict):
            out.append(cast(dict[str, Any], item))
        elif isinstance(item, str) and item.strip():
            sym = item.strip().upper()
            out.append({"symbol": sym, "company_name": sym})
    return out


def _opt_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (SupportsFloat, SupportsIndex, str, bytes, bytearray)):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _opt_int(val: object) -> int | None:
    parsed = _opt_float(val)
    return int(parsed) if parsed is not None else None


def _eq_rank(series_val: object) -> int:
    s = str(series_val)
    if s == "EQ":
        return 0
    if s in ("BE", "BZ", "SM", "ST"):
        return 1
    return 2


def write_json_crlf(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    crlf = re.sub(r"\r\n|\r|\n", "\r\n", text) + "\r\n"
    path.write_bytes(crlf.encode("utf-8"))


def _clean_series(df: Any, col_name: str | None) -> Any:
    """Strips quotes/whitespace and normalizes NaN/null cells to empty strings (never literal 'NAN')."""
    if not col_name or col_name not in df.columns:
        return pd.Series("", index=df.index, dtype="object")
    cleaned: Any = (
        df[col_name]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.strip('"')
        .str.strip("'")
        .str.upper()
    )
    return cleaned.replace({"NAN": "", "NONE": "", "NULL": ""})


def _select_nse_cash_entry(names: list[str]) -> str:
    """Matches cash NSE scrip master by filename (avoids CD/FO files and ignores parent folder names)."""
    for n in names:
        fname = Path(n).name.lower()
        if fname == "nsescripmaster.txt":
            return n
    for n in names:
        fname = Path(n).name.lower()
        if fname.endswith("nsescripmaster.txt") and not fname.startswith(("cd", "fo")):
            return n
    for n in names:
        fname = Path(n).name.lower()
        if "nse" in fname and "cd" not in fname and "fo" not in fname:
            return n
    raise RuntimeError(f"Could not find cash NSE scrip master in zip. Entries: {names}")


def main() -> None:
    if not NIFTY100_CACHE.exists():
        raise FileNotFoundError(f"Missing {NIFTY100_CACHE}. Ensure cache/nifty100_cache.json exists first.")

    nifty_data = _as_str_dict(json.loads(NIFTY100_CACHE.read_text(encoding="utf-8")))
    constituents = _extract_constituents(nifty_data.get("constituents"))

    print("Downloading ICICI Direct SecurityMaster.zip...")
    r: Any = requests.get(SEC_MASTER_URL, timeout=60)
    r.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        nse_entry = _select_nse_cash_entry(zf.namelist())
        raw_bytes = zf.open(nse_entry).read()

    df: Any = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    col_names: list[str] = [str(c).strip().strip('"').strip("'") for c in df.columns]
    df.columns = col_names
    col_map: dict[str, str] = {c.lower(): c for c in col_names}

    code_col = col_map.get("shortname")
    exch_col = col_map.get("exchangecode")
    sym_col = col_map.get("symbol")
    isin_col = col_map.get("isincode")
    series_col = col_map.get("series")
    comp_col = col_map.get("companyname")
    tick_col = col_map.get("ticksize")
    lot_col = col_map.get("lotsize")

    if not code_col or (not exch_col and not sym_col and not isin_col):
        raise RuntimeError(f"Missing expected columns in {nse_entry}: {col_names}")

    df["_shortname"] = _clean_series(df, code_col)
    df["_exch_code"] = _clean_series(df, exch_col)
    df["_symbol"] = _clean_series(df, sym_col)
    df["_isin"] = _clean_series(df, isin_col)
    df["_series"] = _clean_series(df, series_col)

    df["_eq_rank"] = df["_series"].apply(_eq_rank)
    df = df.sort_values(by=["_eq_rank"])

    exch_lookup: Any = (
        df[df["_exch_code"] != ""].drop_duplicates(subset=["_exch_code"]).set_index("_exch_code")
        if exch_col
        else pd.DataFrame()
    )
    sym_lookup: Any = (
        df[df["_symbol"] != ""].drop_duplicates(subset=["_symbol"]).set_index("_symbol")
        if sym_col
        else pd.DataFrame()
    )
    isin_lookup: Any = (
        df[df["_isin"] != ""].drop_duplicates(subset=["_isin"]).set_index("_isin")
        if isin_col
        else pd.DataFrame()
    )

    nse_to_icici: dict[str, str] = {}
    icici_to_nse: dict[str, str] = {}
    duplicate_icici_codes: dict[str, list[str]] = {}
    details: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    for item in constituents:
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym:
            continue
        comp_name = str(item.get("company_name") or sym).strip()
        isin_val = str(item.get("isin") or item.get("isin_code") or "").strip().upper()

        row: Any = None
        match_by: str | None = None
        if not exch_lookup.empty and sym in exch_lookup.index:
            row = exch_lookup.loc[sym]
            match_by = "ExchangeCode"
        elif not sym_lookup.empty and sym in sym_lookup.index:
            row = sym_lookup.loc[sym]
            match_by = "Symbol"
        elif isin_val and not isin_lookup.empty and isin_val in isin_lookup.index:
            row = isin_lookup.loc[isin_val]
            match_by = "ISINCode"

        if row is None:
            missing.append(sym)
            continue
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        icici_code = str(row["_shortname"]).strip().upper()
        if not icici_code:
            missing.append(sym)
            continue

        master_company = str(row[comp_col]).strip() if (comp_col and bool(pd.notna(row[comp_col]))) else ""
        matched_series = str(row["_series"]) if series_col else ""
        matched_isin = str(row["_isin"]) if isin_col else ""
        matched_tick = _opt_float(row[tick_col]) if (tick_col and bool(pd.notna(row[tick_col]))) else None
        matched_lot = _opt_int(row[lot_col]) if (lot_col and bool(pd.notna(row[lot_col]))) else None

        nse_to_icici[sym] = icici_code
        existing_nse = icici_to_nse.get(icici_code)
        if existing_nse is not None and existing_nse != sym:
            dup_list = duplicate_icici_codes.setdefault(icici_code, [existing_nse])
            if sym not in dup_list:
                dup_list.append(sym)
        else:
            icici_to_nse[icici_code] = sym

        details[sym] = {
            "nse_symbol": sym,
            "icici_code": icici_code,
            "company_name": comp_name,
            "master_company_name": master_company,
            "isin": matched_isin,
            "series": matched_series,
            "tick_size": matched_tick,
            "lot_size": matched_lot,
            "matched_by": match_by,
        }

    payload: dict[str, Any] = {
        "source_url": SEC_MASTER_URL,
        "zip_entry_used": nse_entry,
        "matched_count": len(nse_to_icici),
        "total_nifty100": len(constituents),
        "missing_symbols": missing,
        "duplicate_icici_codes": duplicate_icici_codes,
        "nse_to_icici": nse_to_icici,
        "icici_to_nse": icici_to_nse,
        "details": details,
    }
    write_json_crlf(OUT_JSON, payload)
    print(f"Saved {OUT_JSON} | Entry: {nse_entry} | Matched: {len(nse_to_icici)}/{len(constituents)} | Missing: {len(missing)}")
    if missing:
        print("Missing symbols:", missing)
    if duplicate_icici_codes:
        print("Duplicate ICICI codes:", duplicate_icici_codes)


if __name__ == "__main__":
    main()
