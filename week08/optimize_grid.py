"""optimize_grid.py — 936개 조합 최적화와 워크포워드 검증 (2026-12-06 실행한 코드를 한 파일로 정리)
엔진은 v5/v6 틀이다: S&P500 지수(배당 제외) + 데일리 커버드콜 10%(iv_scale 0.75) + 현금 금리 연 3% 고정.
 1) 936개 조합 = 이동평균(150/200/250) × 복귀 확인(0/3/5/10일) × 밴드(0/1/2%) × 신호 주기(매일/월말)
                × 크기 13가지(선물 60% 고정 + 변동성 타깃 6·8·10% × 상한 100·150% × 실현변동성 20·60일)
    각 조합의 앞 기간(~2015) 샤프와 뒤 기간(2016~) 샤프를 구하고 두 값의 상관을 본다.
 2) 워크포워드 = 108개 조합(이동평균 3 × 확인 4 × 밴드 3 × 크기 3) 중, 매년 초 '직전 6년' 샤프 1등을 골라
    그해 1년을 운용(2012~). 같은 기간 고정 규칙(200일·5일·밴드 없음·60%)과 비교한다.
출력: results/grid_936.csv, results/optimize_summary.csv
실행: python optimize_grid.py   (수 분 걸림)
"""
import itertools
import numpy as np, pandas as pd

m = pd.read_csv("data/mkt.csv", index_col=0, parse_dates=True).rename(columns={"^GSPC": "spx", "^VIX": "vix"})[["spx", "vix"]].dropna()
p = m.spx.values; vix = m.vix.values; idx = m.index
r = np.r_[np.nan, p[1:] / p[:-1] - 1]
SMA = {n: pd.Series(p).rolling(n).mean().values for n in (150, 200, 250)}
RV = {n: pd.Series(r).rolling(n).std().values * np.sqrt(252) for n in (20, 60)}
ATM = 0.3989422804014327          # 등가격 하루짜리 콜 값 = 일 변동성 × 이 값
month_end = np.r_[idx[1:].month != idx[:-1].month, True]


def sim(n=200, confirm=5, band=0.0, fut=0.6, cc=0.10, iv=0.75, oc=0.02, vt=None, vmax=1.0, rvw=20, monthly=False, rf=0.03, start=260):
    s = SMA[n]; on = True; cnt = 0; prev = 0; out = np.zeros(len(p))
    for i in range(start, len(p)):
        y = i - 1; R = r[i]
        if not (monthly and not month_end[y]):
            if on and p[y] < s[y] * (1 - band): on = False; cnt = 0
            elif not on:
                cnt = cnt + 1 if p[y] > s[y] * (1 + band) else 0
                on = cnt >= confirm
        f = 0.0
        if on: f = fut if vt is None else min(vmax, vt / max(RV[rvw][y], 1e-4))
        sd = vix[y] / 100 * iv / np.sqrt(252)
        cost = abs(f - prev) * 0.00005; prev = f
        pnl = f * R
        if on and cc > 0:
            n_ = cc * f; pr = sd * ATM; pnl += n_ * (pr - max(R, 0)); cost += n_ * (oc * pr + 0.00002)
        out[i] = pnl + rf / 252 - cost
    return pd.Series(out[start:], idx[start:])


def st(x):
    nav = (1 + x).cumprod(); y = len(x) / 252
    cagr = nav.iloc[-1] ** (1 / y) - 1; vol = x.std() * np.sqrt(252); mdd = (nav / nav.cummax() - 1).min()
    return dict(CAGR=round(cagr * 100, 1), vol=round(vol * 100, 1), sharpe=round((x.mean() * 252 - 0.03) / vol, 2), MDD=round(mdd * 100, 1))


# 1) 936개 조합
rows = []
sizes = [dict(fut=0.6)] + [dict(vt=v, vmax=mx, rvw=w) for v in (0.06, 0.08, 0.10) for mx in (1.0, 1.5) for w in (20, 60)]
for n, cf, b, mo, sz in itertools.product((150, 200, 250), (0, 3, 5, 10), (0, 0.01, 0.02), (False, True), sizes):
    x = sim(n=n, confirm=cf, band=b, monthly=mo, **sz)
    a, i, o = st(x), st(x.loc[:"2015-12-31"]), st(x.loc["2016-01-01":])
    rows.append(dict(n=n, confirm=cf, band=b, monthly=mo, size=("고정60" if "fut" in sz else f"vt{int(sz['vt'] * 100)}_max{sz['vmax']}_rv{sz['rvw']}"),
                     **a, IS_sh=i["sharpe"], OOS_sh=o["sharpe"], IS_mdd=i["MDD"], OOS_mdd=o["MDD"]))
d = pd.DataFrame(rows); d.to_csv("results/grid_936.csv", index=False, encoding="utf-8-sig")
top = d.sort_values("IS_sh", ascending=False).iloc[0]
summary = [("조합 수", len(d)), ("앞 기간·뒤 기간 샤프 상관", round(d.IS_sh.corr(d.OOS_sh), 2)),
           ("앞 기간 1등 조합", f"{top.n}일·확인 {top.confirm}일·밴드 {top.band}·{'월말' if top.monthly else '매일'}·{top['size']}"),
           ("앞 기간 1등의 샤프 (앞 → 뒤)", f"{top.IS_sh} → {top.OOS_sh}")]

# 2) 워크포워드
cfgs = {}
for n, cf, b, sz in itertools.product((150, 200, 250), (0, 3, 5, 10), (0, 0.01, 0.02), ("fix", "vt8", "vt10")):
    kw = dict(fut=0.6) if sz == "fix" else dict(vt=0.08 if sz == "vt8" else 0.10, vmax=1.0, rvw=20)
    cfgs[(n, cf, b, sz)] = sim(n=n, confirm=cf, band=b, **kw)
Rm = pd.DataFrame(cfgs); wf = []
for y in range(2012, 2027):
    tr = Rm.loc[f"{y - 6}-01-01":f"{y - 1}-12-31"]; best = ((tr.mean() * 252 - 0.03) / (tr.std() * np.sqrt(252))).idxmax()
    wf.append(Rm.loc[f"{y}-01-01":f"{y}-12-31", best])
wf = pd.concat(wf); base = Rm[(200, 5, 0, "fix")].loc[wf.index]
summary += [("워크포워드 조합 수", Rm.shape[1]), ("워크포워드 기간", f"{wf.index[0].date()} ~ {wf.index[-1].date()}"),
            ("매년 재최적화 (연수익% / 샤프 / 최대낙폭%)", "{CAGR} / {sharpe} / {MDD}".format(**st(wf))),
            ("같은 기간 고정 규칙 200일·5일·밴드 없음 (연수익% / 샤프 / 최대낙폭%)", "{CAGR} / {sharpe} / {MDD}".format(**st(base)))]
s = pd.DataFrame(summary, columns=["항목", "값"]); s.to_csv("results/optimize_summary.csv", index=False, encoding="utf-8-sig")
print(s.to_string(index=False))
