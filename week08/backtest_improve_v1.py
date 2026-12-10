"""backtest_improve_v1.py (2026-12-07) — v6 보완점 3가지 검증
 1) 단계적 비중: 60% ↔ 30% ↔ 0%  (끄기 단계형 / 켜기 단계형 / PTLC형)
 2) 신호 앙상블: 150·200·250일선(또는 100~300일선 5개) 스위치의 평균
 3) 꺼진 동안 국채·금: 각자 200일선 스위치가 켜져 있을 때만 보유 (ETF 배당 포함 수익률 필요)
숫자는 v6 그대로(밴드 ±1%, 확인 5일) 고정. 전반 2005-10~2015, 후반 2016~ 로 나눠 확인.

데이터
  - etf_px.csv 가 있거나 yfinance 로 받을 수 있으면: SPY·IEF·GLD·BIL·SHY 배당 포함 가격, 신호는 ^GSPC → 1·2·3 전부
  - 없으면: mkt.csv 의 S&P 지수 + 현금 연 3% 가정 → 1·2 만
실행: python backtest_improve_v1.py   → improve_result.csv
"""
import os
from math import sqrt
import numpy as np, pandas as pd

BAND, CONFIRM, W, COST = 0.01, 5, 0.6, 0.00005

def switch(px, ma=200, band=BAND, confirm=CONFIRM):
    """종가 기준 켜짐/꺼짐 (당일 종가로 판단 → 다음 날 적용은 호출부에서 shift)"""
    sma = px.rolling(ma).mean(); on, cnt, out = True, 0, []
    for p, s in zip(px.values, sma.values):
        if not np.isnan(s):
            if on and p < s * (1 - band): on, cnt = False, 0
            elif not on:
                cnt = cnt + 1 if p > s * (1 + band) else 0
                on = cnt >= confirm
        out.append(on)
    return pd.Series(out, px.index)

def staged_exit(px, deep=0.04):
    """끄기 단계형: −1% 아래 → 30%, −4% 아래 → 0%. 복귀는 +1% 위 5일 → 60%"""
    sma = px.rolling(200).mean(); lv, cnt, out = 1.0, 0, []
    for p, s in zip(px.values, sma.values):
        if not np.isnan(s):
            if p < s * (1 - deep): lv = 0.0
            elif p < s * (1 - BAND) and lv == 1.0: lv = 0.5
            if lv < 1.0:
                cnt = cnt + 1 if p > s * (1 + BAND) else 0
                if cnt >= CONFIRM: lv, cnt = 1.0, 0
            else: cnt = 0
        out.append(lv)
    return pd.Series(out, px.index)

def staged_entry(px):
    """켜기 단계형: −1% 아래 → 0%. +1% 위 첫날 → 30%, 5일 연속 → 60%. 30% 중 −1% 아래면 다시 0%"""
    sma = px.rolling(200).mean(); lv, cnt, out = 1.0, 0, []
    for p, s in zip(px.values, sma.values):
        if not np.isnan(s):
            if p < s * (1 - BAND): lv, cnt = 0.0, 0
            elif lv < 1.0:
                cnt = cnt + 1 if p > s * (1 + BAND) else 0
                if cnt >= CONFIRM: lv = 1.0
                elif cnt >= 1: lv = 0.5
                elif lv == 0.5 and cnt == 0: lv = 0.5      # 밴드 안에서는 유지
        out.append(lv)
    return pd.Series(out, px.index)

def ptlc_style(px):
    """PTLC형: −1% 아래 → 30%, 그 상태에서 200일선이 5일 전보다 낮으면 0%. 복귀는 +1% 위 5일 → 60%"""
    sma = px.rolling(200).mean(); sma5 = sma.shift(5); lv, cnt, out = 1.0, 0, []
    for p, s, s5 in zip(px.values, sma.values, sma5.values):
        if not np.isnan(s5):
            if lv == 1.0 and p < s * (1 - BAND): lv, cnt = 0.5, 0
            if lv < 1.0:
                if p < s * (1 - BAND) and s < s5: lv = 0.0
                cnt = cnt + 1 if p > s * (1 + BAND) else 0
                if cnt >= CONFIRM: lv, cnt = 1.0, 0
        out.append(lv)
    return pd.Series(out, px.index)

def stats(r, cash):
    out = {}
    for tag, a, b in (("전체", None, None), ("전반", None, "2015"), ("후반", "2016", None)):
        x, c = r.loc[a:b], cash.loc[a:b]; nav = (1 + x).cumprod(); vol = x.std() * sqrt(252)
        out[f"{tag}_연수익"] = nav.iloc[-1] ** (252 / len(x)) - 1
        out[f"{tag}_샤프"] = (x - c).mean() * 252 / vol
        out[f"{tag}_MDD"] = (nav / nav.cummax() - 1).min()
    return out

def load():
    etf = None
    if os.path.exists("data/etf_px.csv"):
        etf = pd.read_csv("data/etf_px.csv", index_col=0, parse_dates=True)
    else:
        try:
            import yfinance as yf
            etf = yf.download(["^GSPC", "SPY", "IEF", "GLD", "BIL", "SHY"], start="2004-01-01", auto_adjust=True, progress=False)["Close"]
            etf = etf.dropna(subset=["^GSPC"]); etf.to_csv("data/etf_px.csv", encoding="utf-8-sig")
        except Exception as e:
            print("ETF 데이터 없음 → mkt.csv 로 1·2번만 실행:", str(e)[:80])
    return etf

def main():
    etf = load(); rows = {}
    if etf is not None:
        sig = etf["^GSPC"].dropna(); R = etf.pct_change()
        eq = R["SPY"]; cash = R["BIL"].fillna(R["SHY"]).fillna(0)
        src = "SPY·BIL 배당 포함 실제 수익률"; fut = False
    else:
        sig = pd.read_csv("data/mkt.csv", index_col=0, parse_dates=True)["^GSPC"].dropna()
        eq = sig.pct_change(); cash = pd.Series(0.03 / 252, sig.index); src = "S&P 지수(선물 가정: 현금 전액 이자 연 3%)"; fut = True
    start = "2005-10-01"

    def run(level, alt=None):
        """level: 0~1 (1 = 선물 60%). alt: 꺼진 몫에 넣을 대체 자산 일수익(이미 자기 스위치 적용, 현금 초과분)"""
        lv = level.astype(float).shift(1).fillna(1.0).reindex(eq.index).ffill()
        f = W * lv
        r = f * eq + (cash if fut else (1 - f) * cash) - f.diff().abs().fillna(0) * COST
        if alt is not None:
            r = r + (W - f) * alt
        return r.loc[start:].dropna()

    base = switch(sig).astype(float)
    P = {
        "v6 (기준)": base,
        "1a 끄기 단계형 (−1%→30%, −4%→0%)": staged_exit(sig),
        "1b 켜기 단계형 (+1% 첫날 30%, 5일 60%)": staged_entry(sig),
        "1c PTLC형 (−1%→30%, 200일선 꺾이면 0%)": ptlc_style(sig),
        "2a 앙상블 150·200·250일선": sum(switch(sig, m).astype(float) for m in (150, 200, 250)) / 3,
        "2b 앙상블 100·150·200·250·300일선": sum(switch(sig, m).astype(float) for m in (100, 150, 200, 250, 300)) / 5,
    }
    c = cash.loc[start:]
    for k, lv in P.items():
        r = run(lv); s = stats(r, c.reindex(r.index))
        s["평균비중"] = W * lv.loc[start:].mean(); s["전환/년"] = (lv.diff().abs().sum()) / (len(lv.loc[start:]) / 252)
        rows[k] = s
    rows["60% 고정"] = stats((W * eq + (cash if fut else (1 - W) * cash)).loc[start:].dropna(), c)

    if etf is not None:
        alt = {}
        for name, t in (("국채(IEF)", "IEF"), ("금(GLD)", "GLD")):
            on = switch(etf[t].dropna()).shift(1).reindex(eq.index).fillna(False).astype(float)
            alt[name] = on * (R[t] - cash).fillna(0)
            alt[name + " 무조건"] = (R[t] - cash).fillna(0)
        alt["국채+금 반반"] = 0.5 * alt["국채(IEF)"] + 0.5 * alt["금(GLD)"]
        for k in ("국채(IEF)", "금(GLD)", "국채+금 반반", "국채(IEF) 무조건", "금(GLD) 무조건"):
            r = run(base, alt[k]); rows[f"3 꺼지면 {k}"] = stats(r, c.reindex(r.index))
        # 꺼진 구간에서 대체 자산이 실제로 낸 기여
        off = (1 - base.shift(1).fillna(1)).reindex(eq.index).loc[start:]
        print("\n[꺼진 구간 대체 자산 기여, 연환산 %]")
        for k in ("국채(IEF)", "금(GLD)", "국채+금 반반"):
            print(f"  {k}: {(W * off * alt[k].loc[start:]).mean() * 252 * 100:+.2f}")

    res = pd.DataFrame(rows).T
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    show = res.copy()
    for col in show.columns:
        if "샤프" in col or col == "전환/년": show[col] = show[col].round(2)
        else: show[col] = (show[col] * 100).round(1)
    print(f"\n데이터: {src} · 기간 {start} ~ {eq.index[-1].date()}")
    print(show.to_string())
    res.to_csv("results/improve_result.csv", encoding="utf-8-sig")

if __name__ == "__main__":
    main()
