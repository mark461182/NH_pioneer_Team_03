"""compare_ptlc_v1.py (2026-12-07) — 실제 상품 PTLC(Pacer Trendpilot US Large Cap ETF)와 v6 규칙을 같은 기간으로 비교
비교 대상 (PTLC 상장 2015-06-12 이후, 모두 배당 포함 수익률)
  SPY          : S&P500 보유
  PTLC         : 실제 ETF (200일선 5일 규칙, 100% / 50:50 / 단기국채)
  v6규칙 100%  : 우리 스위치(−1% 하루 끄기, +1% 5일 켜기)를 SPY 100% ↔ 단기국채(BIL)로 적용 → 규칙만 비교
  v6 (60%)     : 켜짐일 때 SPY 60% + BIL 40%, 꺼짐일 때 BIL 100% → 우리 전략 비중
  60% 고정     : SPY 60% + BIL 40%
실행: python compare_ptlc_v1.py   → ptlc_compare.csv, ptlc_yearly.csv, ptlc_compare.png
"""
from math import sqrt
import numpy as np, pandas as pd

MA, BAND, CONFIRM = 200, 0.01, 5

def load():
    import yfinance as yf
    px = yf.download(["^GSPC", "SPY", "PTLC", "BIL"], start="2014-01-01", auto_adjust=True, progress=False)["Close"]
    return px.dropna(subset=["^GSPC"])

def switch(spx):
    sma = spx.rolling(MA).mean(); on, cnt, out = True, 0, []
    for p, s in zip(spx, sma):
        if not np.isnan(s):
            if on and p < s * (1 - BAND): on, cnt = False, 0
            elif not on:
                cnt = cnt + 1 if p > s * (1 + BAND) else 0
                on = cnt >= CONFIRM
        out.append(on)
    return pd.Series(out, spx.index).shift(1).fillna(True).astype(bool)   # 전일 신호 → 당일 적용

def stats(r, rf):
    nav = (1 + r).cumprod(); yrs = len(r) / 252; vol = r.std() * sqrt(252)
    return {"연수익": nav.iloc[-1] ** (1 / yrs) - 1, "변동성": vol, "샤프": (r - rf).mean() * 252 / vol,
            "최대낙폭": (nav / nav.cummax() - 1).min(), "누적": nav.iloc[-1] - 1}

def main():
    px = load(); pos = switch(px["^GSPC"])
    R = px[["SPY", "PTLC", "BIL"]].pct_change()
    start = R["PTLC"].first_valid_index()
    R = R.loc[start:].dropna(); pos = pos.loc[R.index]
    out = pd.DataFrame({
        "SPY": R.SPY, "PTLC": R.PTLC,
        "v6규칙 100%": np.where(pos, R.SPY, R.BIL),
        "v6 (60%)": np.where(pos, 0.6 * R.SPY + 0.4 * R.BIL, R.BIL),
        "60% 고정": 0.6 * R.SPY + 0.4 * R.BIL}, index=R.index)
    res = pd.DataFrame({k: stats(out[k], R.BIL) for k in out}).T
    yearly = out.groupby(out.index.year).apply(lambda d: (1 + d).prod() - 1)
    pd.set_option("display.width", 200)
    print(f"기간: {R.index[0].date()} ~ {R.index[-1].date()} · v6 꺼짐 비율 {(~pos).mean():.0%}")
    print((res * [100, 100, 1, 100, 100]).round(2).to_string())
    print("\n연도별 수익률(%)\n", (yearly * 100).round(1).to_string())
    res.to_csv("results/ptlc_compare.csv", encoding="utf-8-sig"); yearly.to_csv("results/ptlc_yearly.csv", encoding="utf-8-sig")
    (1 + out).cumprod().to_csv("results/ptlc_nav.csv", encoding="utf-8-sig")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw=dict(height_ratios=[3, 2]))
        nav = (1 + out).cumprod()
        for k in out: ax[0].plot(nav[k], label=k); ax[1].plot((nav[k] / nav[k].cummax() - 1) * 100, label=k)
        ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("누적수익 (배당 포함)"); ax[1].set_title("낙폭 (%)")
        fig.tight_layout(); fig.savefig("screenshots/ptlc_compare.png", dpi=120)
    except Exception as e:
        print("그래프 생략:", e)

if __name__ == "__main__":
    main()
