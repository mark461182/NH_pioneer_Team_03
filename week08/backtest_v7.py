"""backtest_v7.py (2026-12-07) — v7 최종 백테스트
v7 = S&P500 200일선 스위치(±1%, 복귀 5일) 켜짐 → 주식 60%
     꺼짐 + 국채(IEF) 200일선 스위치 켜짐 → 국채 60%
     둘 다 꺼짐 → 현금
데이터: data/etf_px.csv (SPY·IEF·BIL 배당 포함, ^GSPC 신호) — backtest_improve_v1.py 실행 시 생성
실행: python backtest_v7.py → results/v7_result.csv, results/v7_yearly.csv, screenshots/v7_equity.png
"""
from math import sqrt
import numpy as np, pandas as pd

MA, BAND, CONFIRM, W, COST = 200, 0.01, 5, 0.6, 0.00005
START = "2005-10-01"


def switch(px):
    sma = px.rolling(MA).mean(); on, cnt, out = True, 0, []
    for p, s in zip(px.values, sma.values):
        if not np.isnan(s):
            if on and p < s * (1 - BAND): on, cnt = False, 0
            elif not on:
                cnt = cnt + 1 if p > s * (1 + BAND) else 0
                on = cnt >= CONFIRM
        out.append(on)
    return pd.Series(out, px.index)


def stats(r, cash):
    nav = (1 + r).cumprod(); vol = r.std() * sqrt(252)
    return {"연수익": nav.iloc[-1] ** (252 / len(r)) - 1, "변동성": vol,
            "샤프": (r - cash).mean() * 252 / vol, "최대낙폭": (nav / nav.cummax() - 1).min()}


def main():
    e = pd.read_csv("data/etf_px.csv", index_col=0, parse_dates=True)
    R = e.pct_change(); cash = R["BIL"].fillna(R["SHY"]).fillna(0)
    eq_on = switch(e["^GSPC"].dropna()).shift(1).reindex(R.index).ffill().fillna(True).astype(bool)
    bd_on = switch(e["IEF"].dropna()).shift(1).reindex(R.index).ffill().fillna(False).astype(bool)
    w_eq = W * eq_on; w_bd = W * (~eq_on & bd_on)
    turn = (w_eq.diff().abs() + w_bd.diff().abs()).fillna(0)
    out = pd.DataFrame({
        "v7": w_eq * R.SPY + w_bd * R.IEF + (1 - w_eq - w_bd) * cash - turn * COST,
        "v6": w_eq * R.SPY + (1 - w_eq) * cash - w_eq.diff().abs().fillna(0) * COST,
        "60% 고정": W * R.SPY + (1 - W) * cash,
        "S&P500": R.SPY,
    }).loc[START:].dropna()
    c = cash.loc[out.index]
    rows = {}
    for k in out:
        for tag, a, b in (("전체", None, None), ("전반", None, "2015"), ("후반", "2016", None)):
            s = stats(out[k].loc[a:b], c.loc[a:b])
            rows.setdefault(k, {}).update({f"{tag}_{m}": v for m, v in s.items()})
    res = pd.DataFrame(rows).T
    st = pd.Series(np.where(eq_on, "주식", np.where(bd_on, "국채", "현금")), R.index).loc[START:]
    yearly = out.groupby(out.index.year).apply(lambda d: (1 + d).prod() - 1)
    pd.set_option("display.width", 200)
    print(f"기간 {out.index[0].date()} ~ {out.index[-1].date()} · 상태 비율:",
          (st.value_counts(normalize=True) * 100).round(0).to_dict())
    show = res[["전체_연수익", "전체_샤프", "전체_최대낙폭", "전반_샤프", "후반_샤프"]].copy()
    for col in show:
        show[col] = show[col].round(2) if "샤프" in col else (show[col] * 100).round(1)
    print(show.to_string())
    print("\n연도별(%)\n", (yearly * 100).round(1).to_string())
    print("\n현재 상태:", st.iloc[-1], "(", st.index[-1].date(), ")")
    res.to_csv("results/v7_result.csv", encoding="utf-8-sig"); yearly.to_csv("results/v7_yearly.csv", encoding="utf-8-sig")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]; plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw=dict(height_ratios=[3, 2]))
        nav = (1 + out).cumprod()
        for k in out:
            ax[0].plot(nav[k], label=k); ax[1].plot((nav[k] / nav[k].cummax() - 1) * 100, label=k)
        ax[0].set_yscale("log"); ax[0].legend(); ax[1].legend(); fig.tight_layout(); fig.savefig("screenshots/v7_equity.png", dpi=120)
    except Exception as ex:
        print("그래프 생략:", ex)
    return out, st


if __name__ == "__main__":
    main()
