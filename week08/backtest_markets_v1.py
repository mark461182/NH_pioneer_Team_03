"""backtest_markets_v1.py  (2026-12-07)
200일선 스위치(v6 규칙)가 S&P 말고 다른 시장에서도 통하는지 확인.

규칙 (v6와 동일, 콜 매도는 기여≈0이라 제외)
  - 끄기: 전일 종가 < 200일선 × 0.99
  - 켜기: 전일 종가 > 200일선 × 1.01 인 날이 5일 연속
  - 켜짐: 지수 60% 보유 / 꺼짐: 0%, 현금 이자 rf 는 항상
  - 비교: 100% 보유, 60% 고정 보유(같은 평균 노출에서 스위치 효과만 분리)

실행 (PC, yfinance 필요):
  python backtest_markets_v1.py              # 기본 시장 전부 다운로드
  python backtest_markets_v1.py --csv mkt.csv --col ^GSPC --name S&P500   # 로컬 파일 1개
결과: markets_result.csv, markets_equity.png
"""
import argparse
from math import sqrt

import numpy as np
import pandas as pd

MARKETS = {
    "S&P500": "^GSPC", "나스닥100": "^NDX", "러셀2000": "^RUT",
    "코스피": "^KS11", "닛케이225": "^N225", "독일 DAX": "^GDAXI",
    "유로스톡스50": "^STOXX50E", "영국 FTSE100": "^FTSE", "홍콩 항셍": "^HSI",
    "금": "GC=F", "미국 10년국채": "ZN=F", "원유(WTI)": "CL=F", "비트코인": "BTC-USD",
}


def switch(px, band=0.01, confirm=5, w=0.6, rf=0.03, cost=0.00005, ma=200):
    px = px.dropna()
    d = pd.DataFrame({"px": px, "ret": px.pct_change(), "sma": px.rolling(ma).mean()}).dropna()
    on, cnt, prev, out = True, 0, 0.0, []
    for i in range(1, len(d)):
        y = d.iloc[i - 1]
        if on and y.px < y.sma * (1 - band):
            on, cnt = False, 0
        elif not on:
            cnt = cnt + 1 if y.px > y.sma * (1 + band) else 0
            on = cnt >= confirm
        f = w if on else 0.0
        r = f * d.ret.iloc[i] + rf / 252 - abs(f - prev) * cost
        prev = f
        out.append((d.index[i], on, d.ret.iloc[i], r))
    o = pd.DataFrame(out, columns=["date", "on", "mkt", "strat"]).set_index("date")
    o["fixed60"] = w * o.mkt + rf / 252
    return o


def stats(r, rf=0.03):
    nav = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * sqrt(252)
    return cagr, vol, (r.mean() * 252 - rf) / vol, (nav / nav.cummax() - 1).min()


def evaluate(name, px):
    o = switch(px)
    row = {"시장": name, "시작": o.index[0].strftime("%Y-%m"), "켜짐비율": o.on.mean()}
    for k, col in (("전략", "strat"), ("100%보유", "mkt"), ("60%고정", "fixed60")):
        c, v, s, m = stats(o[col])
        row.update({f"{k}_연수익": c, f"{k}_샤프": s, f"{k}_MDD": m})
    off = ~o.on
    row["꺼짐구간_변동성"] = o.mkt[off].std() * sqrt(252) if off.sum() > 20 else np.nan
    row["켜짐구간_변동성"] = o.mkt[o.on].std() * sqrt(252)
    return row, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--col"); ap.add_argument("--name", default="로컬")
    ap.add_argument("--start", default="2005-01-01")
    a = ap.parse_args()
    if a.csv:
        series = {a.name: pd.read_csv(a.csv, index_col=0, parse_dates=True)[a.col]}
    else:
        import yfinance as yf
        raw = yf.download(list(MARKETS.values()), start=a.start, auto_adjust=False, progress=False)["Close"]
        series = {n: raw[t] for n, t in MARKETS.items() if t in raw}
    rows, curves = [], {}
    for n, px in series.items():
        px = px.dropna()
        if len(px) < 500:
            print("데이터 부족:", n); continue
        row, o = evaluate(n, px)
        rows.append(row); curves[n] = o
    res = pd.DataFrame(rows).set_index("시장")
    pd.set_option("display.width", 200)
    show = res[["시작", "켜짐비율", "전략_연수익", "전략_샤프", "전략_MDD", "60%고정_샤프", "60%고정_MDD",
                "100%보유_샤프", "100%보유_MDD", "켜짐구간_변동성", "꺼짐구간_변동성"]]
    print(show.round(2).to_string())
    res.to_csv("results/markets_result.csv", encoding="utf-8-sig")
    try:
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "sans-serif"]
        n = len(curves); cols = 3; rws = -(-n // cols)
        fig, axs = plt.subplots(rws, cols, figsize=(5 * cols, 3 * rws))
        for ax, (k, o) in zip(np.ravel(axs), curves.items()):
            ax.plot((1 + o.strat).cumprod(), label="전략"); ax.plot((1 + o.fixed60).cumprod(), label="60%고정", alpha=.7)
            ax.set_yscale("log"); ax.set_title(k); ax.legend(fontsize=7)
        for ax in np.ravel(axs)[n:]:
            ax.axis("off")
        fig.tight_layout(); fig.savefig("screenshots/markets_equity.png", dpi=120)
    except Exception as e:
        print("그래프 생략:", e)


if __name__ == "__main__":
    main()
