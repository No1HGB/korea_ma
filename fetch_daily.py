# -*- coding: utf-8 -*-
"""KIS API에서 KRX 선물 일봉(OHLCV)을 수집해 data/daily/{월물코드}.csv 로 저장.

상품별 분기 월물(2026-03/06/09)을 각각 조회한다. API 보존 범위상 2025-12물
이전은 조회 불가하므로 세 월물이 확보 가능한 전체 히스토리다.
연속 시계열 구성(롤 스티칭)은 backtest.py 에서 수행한다.

usage: python fetch_daily.py
"""
import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "daily"
BASE = "https://openapi.koreainvestment.com:9443"

# 유동성 있는 KRX 선물 5종: 주식지수 2, 금리 2, 통화 1 (크로스에셋)
# name: (시장구분코드, 종목코드 프리픽스, 호가 최소단위 tick)
PRODUCTS = {
    "K200":  ("F",  "A01", 0.05),
    "KQ150": ("F",  "A06", 0.10),
    "KTB3":  ("CF", "A65", 0.01),
    "KTB10": ("CF", "A67", 0.01),
    "USD":   ("CF", "A75", 0.10),
}
CONTRACTS = ["603", "606", "609"]  # 연도 끝자리(6=2026) + 결제월


def _env() -> dict:
    return dict(ln.split("=", 1) for ln in (ROOT / ".env").read_text().splitlines()
                if "=" in ln)


def _token(env: dict) -> str:
    cache = OUT / ".kis_token.json"
    if cache.exists():
        saved = json.loads(cache.read_text())
        if time.time() - saved["issued_at"] < 20 * 3600:
            return saved["access_token"]
    r = requests.post(BASE + "/oauth2/tokenP", json={
        "grant_type": "client_credentials",
        "appkey": env["KIS_KEY"], "appsecret": env["KIS_SECRET"]})
    r.raise_for_status()
    tok = r.json()
    tok["issued_at"] = time.time()
    cache.write_text(json.dumps(tok))
    return tok["access_token"]


def fetch_contract(code: str, mkt: str, token: str, env: dict) -> pd.DataFrame:
    """일봉 전체 히스토리 조회. 응답이 100행 제한이라 날짜를 거슬러 페이지네이션."""
    rows, d2 = [], dt.date.today().strftime("%Y%m%d")
    while True:
        r = requests.get(
            BASE + "/uapi/domestic-futureoption/v1/quotations/inquire-daily-fuopchartprice",
            params={"FID_COND_MRKT_DIV_CODE": mkt, "FID_INPUT_ISCD": code,
                    "FID_INPUT_DATE_1": "20200101", "FID_INPUT_DATE_2": d2,
                    "FID_PERIOD_DIV_CODE": "D"},
            headers={"authorization": "Bearer " + token, "appkey": env["KIS_KEY"],
                     "appsecret": env["KIS_SECRET"], "tr_id": "FHKIF03020100",
                     "custtype": "P"})
        r.raise_for_status()
        page = [x for x in r.json().get("output2", []) if x.get("stck_bsop_date")]
        if not page:
            break
        rows += page
        last = dt.datetime.strptime(page[-1]["stck_bsop_date"], "%Y%m%d").date()
        d2 = (last - dt.timedelta(days=1)).strftime("%Y%m%d")
        time.sleep(0.1)

    df = pd.DataFrame(rows).rename(columns={
        "stck_bsop_date": "date", "futs_oprc": "open", "futs_hgpr": "high",
        "futs_lwpr": "low", "futs_prpr": "close", "acml_vol": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    cols = ["open", "high", "low", "close", "volume"]
    df[cols] = df[cols].apply(pd.to_numeric)
    df = df[["date"] + cols].set_index("date").sort_index()
    return df[df.index < pd.Timestamp.today().normalize()]  # 당일(미완결 봉) 제외


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = _env()
    token = _token(env)
    for name, (mkt, prefix, _) in PRODUCTS.items():
        for c in CONTRACTS:
            code = prefix + c
            df = fetch_contract(code, mkt, token, env)
            df.to_csv(OUT / f"{code}.csv")
            print(f"{name} {code}: {len(df)} rows "
                  f"{df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")


if __name__ == "__main__":
    main()
