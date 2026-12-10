"""backtest_v7_callbuy_proto.py  (2026-12-07, 간이 검증용)
v6 + 현금 구간 콜 매수 2가지 변형 검증.
 A) 현금 구간 동안 매달 1개월 등가격 콜 매수 (예산 = 연 budget × NAV)
 B) 복귀 확인(+1% 위로 올라온 뒤 5일 대기) 동안만 선물 비중만큼 콜 보유
가정: 콜 변동성 = VIX × k (1~3개월물 실측 없음), 거래비용 = 프리미엄 3%.
실행: python backtest_v7_callbuy_proto.py  (같은 폴더에 backtest_simple_v6.py, mkt.csv 필요)
결과(2026-12-07): A 연 7.4%/샤프 0.68, B 연 7.4%/샤프 0.67 → v6(7.5%/0.70) 대비 개선 없음
"""
import numpy as np, pandas as pd
from math import sqrt, log
from scipy.stats import norm
import backtest_simple_v6 as b
def bs(S,K,T,v,r=0.03):
    if T<=1e-9: return max(S-K,0)
    d1=(log(S/K)+(r+v*v/2)*T)/(v*sqrt(T)); d2=d1-v*sqrt(T)
    return S*norm.cdf(d1)-K*np.exp(-r*T)*norm.cdf(d2)
def run7(m, budget=0.02, k=1.0, tenor=21, mode="budget", notl=0.3, oc=0.03):
    o=b.run(m); d=m.reindex(o.index)
    nav=1.0; pos=None; rows=[]
    for i,(t,r) in enumerate(o.iterrows()):
        S=d.spx.iloc[i]; v=d.vix.iloc[i]/100*k
        base=r.total; opt=0.0
        if pos:  # MTM
            pos['T']-=1/252
            val=pos['q']*bs(S,pos['K'],max(pos['T'],0),v)
            opt=(val-pos['val'])/nav; pos['val']=val
            if r.on or pos['T']<=1e-6:
                opt-= oc*val/nav if r.on else 0; pos=None
        if (not r.on) and pos is None:
            prem1=bs(S,S,tenor/252,v)
            spend = budget*tenor/252*nav if mode=="budget" else notl*nav/S*prem1
            q=spend/prem1; pos=dict(q=q,K=S,T=tenor/252,val=spend)
            opt-= spend*(1+oc)/nav - spend/nav  # cost only; premium is in val
            opt-= 0  
            # premium paid moves cash->option: no nav change except cost
        nav*=1+base+opt
        rows.append(dict(date=t,on=r.on,nav=nav,opt=opt))
    x=pd.DataFrame(rows).set_index('date'); return o,x
def st(nav):
    r=nav.pct_change().dropna(); c=(nav.iloc[-1]/nav.iloc[0])**(252/len(r))-1; v=r.std()*sqrt(252)
    return f"{c*100:.1f}% / 샤프 {(r.mean()*252-0.03)/v:.2f} / MDD {(nav/nav.cummax()-1).min()*100:.1f}%"
m=b.load('data/mkt.csv')
o,_=run7(m); print('v6', st(o.nav))
for k in (0.9,1.0,1.1):
  for bud in (0.01,0.02,0.03):
    _,x=run7(m,budget=bud,k=k); print('budget',bud,'k',k, st(x.nav), 'opt/yr %.2f%%'%(x.opt.sum()/21.9*100))
for n in (0.2,0.3):
    _,x=run7(m,mode='notl',notl=n); print('notional',n, st(x.nav),'opt/yr %.2f%%'%(x.opt.sum()/21.9*100))
print('---episodes')
for lab,kw in (('budget2%',dict(budget=0.02)),('notl30%',dict(mode='notl',notl=0.3))):
    _,x=run7(m,**kw)
    for a,bb in (('2008-01','2009-08'),('2011-08','2011-12'),('2015-08','2016-04'),('2018-10','2019-03'),('2020-02','2020-07'),('2022-01','2023-02'),('2025-03','2025-06'),('2026-11','2026-11')):
        print(lab,a,bb,'%.2f%%'%(x.opt[a:bb].sum()*100))

print('--- 변형 B')
import numpy as np, pandas as pd
from math import sqrt
def run7b(m, notl=0.6, k=1.0, tenor=21, oc=0.03, band=0.01):
    o=b.run(m); d=m.reindex(o.index).copy()
    d['sma']=m.spx.rolling(200).mean().reindex(o.index)
    nav=1.0; pos=None; rows=[]
    for i,(t,r) in enumerate(o.iterrows()):
        S=d.spx.iloc[i]; v=d.vix.iloc[i]/100*k; opt=0.0
        if pos:
            pos['T']-=1/252; val=pos['q']*bs(S,pos['K'],max(pos['T'],0),v)
            opt=(val-pos['val'])/nav; pos['val']=val
        prev=d.iloc[i-1] if i>0 else d.iloc[0]
        above = prev.spx > prev.sma*(1+band)
        want = (not r.on) and above
        if pos and (not want):
            opt-=oc*pos['val']/nav; pos=None
        if want and pos is None:
            prem=bs(S,S,tenor/252,v); q=notl*nav/S; pos=dict(q=q,K=S,T=tenor/252,val=q*prem)
            opt-=oc*q*prem/nav
        nav*=1+r.total+opt
        rows.append(dict(date=t,on=r.on,hold=pos is not None,nav=nav,opt=opt))
    return o,pd.DataFrame(rows).set_index('date')
for k in (0.9,1.0,1.1):
    o,x=run7b(m,k=k); print('k',k,st(x.nav),'opt/yr %.2f%%'%(x.opt.sum()/21.9*100),'hold days %d'%x.hold.sum())
o,x=run7b(m)
for a,bb in (('2009-03','2009-09'),('2010-08','2010-10'),('2012-01','2012-02'),('2016-03','2016-05'),('2019-01','2019-03'),('2020-04','2020-07'),('2023-01','2023-03'),('2025-04','2025-06')):
    print(a,bb,'%.2f%%'%(x.opt[a:bb].sum()*100))
