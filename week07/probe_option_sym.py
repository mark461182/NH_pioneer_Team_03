"""
옵션 주문용 종목코드 형식 찾기 (주문은 보내지 않음 — 주문가능수량·현재가 조회만)
옵션 체인이 주는 코드(O_EW1Z26-C7395.0)로 주문하면 '종목및품목정보조회 오류'가 나서,
여러 형식을 조회 API에 넣어보고 통과하는 형식을 찾는다.

실행: python probe_option_sym.py
"""
import collect_0dte_iv_v4 as C

c = C.NH("paper")
fut, F = C.front_es(c)
found = [f for f in C.find_series(c) if f[1] >= 1]
series = min(found, key=lambda f: f[1])[0]
chain = c.chain(series)
rows = [r for r in chain.get("Occurs1") or [] if C.num(r.get("occurs1_strk_pric")) > 0]
r = min(rows, key=lambda r: abs(C.num(r.get("occurs1_strk_pric")) - F))
k = C.num(r["occurs1_strk_pric"])
raw = str(r.get("occurs1_c_sym") or "").strip()
base = series[2:]                       # O_EW1Z26 → EW1Z26
ki = int(k) if k == int(k) else k
print(f"시리즈 {series} · 등가격 {k} · 체인 코드 {raw}")
print("체인 행 원문:", {kk: v for kk, v in r.items() if kk.startswith("occurs1_c_")})

cands = [raw, raw.replace("O_", ""), f"{series} C{ki}", f"{series}C{ki}", f"{base} C{ki}", f"{base}C{ki}",
         f"{base}-C{ki}", f"{series}-C{ki}", f"{base} C{k}", f"O_{base}C{ki}", f"{base}C{int(k*100)}"]
seen = []
for s in cands:
    if s in seen:
        continue
    seen.append(s)
    res = []
    for name, path, body in [
        ("현재가", "/trade/v1/overseas/price", {"Iccurs1": [{"iccurs1_exch_cd": "OCME", "iccurs1_sym": s}]}),
        ("주문가능수량", "/trade/v1/overseas/orderable-quantity",
         {"sym": s, "glb_ord_tp_cd": "2", "ord_pric": "1.00", "stop_pric": ""}),
    ]:
        try:
            b = c.post(path, body)
            res.append(f"{name} OK {str(b)[:120]}")
        except RuntimeError as e:
            res.append(f"{name} X {str(e)[-90:]}")
    print(f"\n[{s}]")
    for x in res:
        print("   ", x)
