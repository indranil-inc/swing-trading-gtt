"""
build_icici_symbol_map.py - Build cache/icici_symbol_map.json from ICICI Direct SecurityMaster.zip
- Reads cache/nifty100_cache.json
- Downloads official ICICI Direct SecurityMaster.zip and opens exact NSEScripMaster.txt (cash market)
- Matches NIFTY 100 constituents across ExchangeCode, Symbol, and ISINCode (preferring EQ series)
- Writes cache/icici_symbol_map.json with strict CRLF (\r\n) line endings
"""

import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
NIFTY100_CACHE = CACHE_DIR / "nifty100_cache.json"
OUT_JSON = CACHE_DIR / "icici_symbol_map.json"
SEC_MASTER_URL = "https://directlink.icicidirect.com/NewSecurityMaster/SecurityMaster.zip"


def write_json_crlf(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    crlf = re.sub(r"\r\n|\r|\n", "\r\n", text) + "\r\n"
    path.write_bytes(crlf.encode("utf-8"))


def _clean_series(df: pd.DataFrame, col_name: str | None) -> pd.Series | None:
    if not col_name or col_name not in df.columns:
        return None
    return df[col_name].astype(str).str.strip().str.strip('"').str.strip("'").str.upper()


def _select_nse_cash_entry(names: list[str]) -> str:
    # Exact match for NSEScripMaster.txt first (avoids CDNSEScripMaster.txt / FONSEScripMaster.txt)
    for n in names:
        if n.lower().endswith("nsescripmaster.txt") and "cd" not in n.lower() and "fo" not in n.lower():
            return n
    for n in names:
        if "nse" in n.lower() and "cd" not in n.lower() and "fo" not in n.lower():
            return n
    raise RuntimeError(f"Could not find cash NSE scrip master in zip. Entries: {names}")


def main() -> None:
    if not NIFTY100_CACHE.exists():
        raise FileNotFoundError(f"Missing {NIFTY100_CACHE}. Run opportunity_discovery.py once first.")

    nifty_data = json.loads(NIFTY100_CACHE.read_text(encoding="utf-8"))
    constituents = nifty_data["constituents"]

    print("Downloading ICICI Direct SecurityMaster.zip...")
    r = requests.get(SEC_MASTER_URL, timeout=60)
    r.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        nse_entry = _select_nse_cash_entry(zf.namelist())
        raw_bytes = zf.open(nse_entry).read()

    df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    code_col = col_map.get("shortname")
    exch_col = col_map.get("exchangecode")
    sym_col = col_map.get("symbol")
    isin_col = col_map.get("isincode")
    series_col = col_map.get("series")
    comp_col = col_map.get("companyname")
    tick_col = col_map.get("ticksize")
    lot_col = col_map.get("lotsize")

    if not code_col or (not exch_col and not sym_col and not isin_col):
        raise RuntimeError(f"Missing expected columns in {nse_entry}: {list(df.columns)}")

    df["_shortname"] = _clean_series(df, code_col)
    df["_exch_code"] = _clean_series(df, exch_col)
    df["_symbol"] = _clean_series(df, sym_col)
    df["_isin"] = _clean_series(df, isin_col)
    df["_series"] = _clean_series(df, series_col)

    df["_eq_rank"] = df["_series"].apply(lambda s: 0 if s == "EQ" else (1 if s in ("BE", "BZ", "SM", "ST") else 2))
    df = df.sort_values(by=["_eq_rank"])

    exch_lookup = df[df["_exch_code"] != ""].drop_duplicates(subset=["_exch_code"]).set_index("_exch_code") if exch_col else pd.DataFrame()
    sym_lookup = df[df["_symbol"] != ""].drop_duplicates(subset=["_symbol"]).set_index("_symbol") if sym_col else pd.DataFrame()
    isin_lookup = df[df["_isin"] != ""].drop_duplicates(subset=["_isin"]).set_index("_isin") if isin_col else pd.DataFrame()

    nse_to_icici: dict[str, str] = {}
    icici_to_nse: dict[str, str] = {}
    details: dict[str, dict] = {}
    missing: list[str] = []

    for item in constituents:
        sym = str(item.get("symbol", "")).strip().upper()
        comp_name = str(item.get("company_name", sym)).strip()
        isin_val = str(item.get("isin") or item.get("isin_code") or "").strip().upper()

        row = None
        match_by = None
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

        icici_code = str(row["_shortname"]).strip().upper()
        if not icici_code or icici_code == "NAN":
            missing.append(sym)
            continue

        master_company = str(row[comp_col]).strip() if comp_col and pd.notna(row[comp_col]) else ""
        matched_series = str(row["_series"]) if series_col else ""
        matched_isin = str(row["_isin"]) if isin_col else ""
        matched_tick = float(row[tick_col]) if tick_col and pd.notna(row[tick_col]) else None
        matched_lot = int(float(row[lot_col])) if lot_col and pd.notna(row[lot_col]) else None

        nse_to_icici[sym] = icici_code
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

    payload = {
        "source_url": SEC_MASTER_URL,
        "zip_entry_used": nse_entry,
        "matched_count": len(nse_to_icici),
        "total_nifty100": len(constituents),
        "missing_symbols": missing,
        "nse_to_icici": nse_to_icici,
        "icici_to_nse": icici_to_nse,
        "details": details,
    }
    write_json_crlf(OUT_JSON, payload)
    print(f"Saved {OUT_JSON} | Entry: {nse_entry} | Matched: {len(nse_to_icici)}/{len(constituents)} | Missing: {len(missing)}")
    if missing:
        print("Missing symbols:", missing)


if __name__ == "__main__":
    main()
