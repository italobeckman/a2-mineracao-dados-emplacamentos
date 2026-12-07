"""Validação ponta a ponta do app Emplacamotors.

Suba o app (local ou Docker) e rode, na raiz do repositório:

    python app/validar_app.py http://localhost:8000 .

Confere rotas, paridade do Panorama com app/dados/previsoes_teste_app.csv (1.706 linhas,
WMAPE 21,57%), previsões conhecidas, meses futuros, recusas (422/404) e 54 consultas
simultâneas. Precisa de pandas e numpy. Termina com "OK: N | falhas: 0".
"""
import json, sys, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np

BASE = sys.argv[1]; RAIZ = sys.argv[2]
ok = falhas = 0
def checar(nome, cond, extra=""):
    global ok, falhas
    if cond: ok += 1
    else: falhas += 1; print("FALHOU:", nome, extra)
def get(p):
    with urllib.request.urlopen(BASE + p, timeout=60) as r: return r.status, json.loads(r.read() or b"null") if "json" in r.headers.get("Content-Type","") else r.read()
def post(body):
    req = urllib.request.Request(BASE + "/prever", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())

# 1. rotas
for p in ["/", "/health", "/sobre", "/metricas", "/importancia", "/marcas", "/cenario?mes=2026-11",
          "/static/vendor/highcharts/highcharts.js", "/static/vendor/highcharts/treemap.js"]:
    s, _ = get(p); checar(f"rota {p}", s == 200, s)

# 2. Panorama = avaliação mês a mês (1.706 linhas, WMAPE 21,57%)
prev = pd.read_csv(f"{RAIZ}/app/dados/previsoes_teste_app.csv")
linhas = []
for mes in sorted(prev.mes.unique()):
    _, cat = get(f"/catalogo?mes={mes}")
    linhas += [(i["mes"], i["marca"], i["modelo_base"], i["previsto"], i["real"]) for i in cat["itens"]]
cat = pd.DataFrame(linhas, columns=["mes", "marca", "modelo_base", "previsto_api", "real_api"])
m = prev.merge(cat, on=["mes", "marca", "modelo_base"])
checar("catálogo cobre 1.706 linhas", len(cat) == 1706 and len(m) == 1706, len(cat))
checar("previsões do catálogo = CSV", (m.previsto - m.previsto_api).abs().max() < 0.01)
wm = 100 * (m.previsto_api - m.real_api).abs().sum() / m.real_api.sum()
checar("WMAPE do Panorama 21,57%", round(wm, 2) == 21.57, wm)
_, met = get("/metricas"); _, sobre = get("/sobre")
checar("métricas: escolhido = 21,57%", next(x for x in met["modelos"] if x["destaque"])["wmape"] == 21.57)
checar("metadados .pkl = 22,23%", sobre["metricas_pkl_teste"]["wmape"] == 22.23)
checar("faixas somam 1.706 obs.", sum(f["n_obs"] for f in met["faixas_porte"]) == 1706)

# 3. Prever: teste, futuro, overrides, 422
s, d = post({"marca": "Volkswagen", "modelo_base": "Polo", "mes": "2026-06"})
checar("Polo jun/26 = 8.879,85 (pkl)", s == 200 and d["previsto"] == 8879.85, d.get("previsto"))
checar("Polo jun/26 avaliação mensal = 9.102,7", d["previsao_avaliacao_mensal"] == 9102.7)
checar("SHAP presente e reconstrói", d["explicacao"] and abs(d["explicacao"]["previsao_explicada"] - d["previsto"]) < 50)
checar("histórico marca o corte", all(("publicado_no_corte" in h) for h in d["historico"]))
for mes in ["2026-10", "2026-11"]:
    s, d = post({"marca": "Fiat", "modelo_base": "Strada", "mes": mes})
    checar(f"futuro {mes} responde sem real", s == 200 and d["real"] is None and d["modelo_usado"]["tipo_mes"] == "futuro")
s, d = post({"marca": "Fiat", "modelo_base": "Strada", "mes": "2026-11", "atributos_override": {"juros": 2.5}})
checar("cenário: previsto e publicado", s == 200 and d["override_aplicado"] and d["previsto_publicado"] is not None)
for corpo, nome in [({"juros": -1}, "juros negativo"), ({"juro": 2}, "campo inexistente"), ({"mes_do_ano": 13}, "mês 13"),
                    ({"unidades_t2": None}, "vazio")]:
    s, _ = post({"marca": "Fiat", "modelo_base": "Strada", "mes": "2026-09", "atributos_override": corpo})
    checar(f"422 para {nome}", s == 422, s)
s, _ = post({"marca": "Fiat", "modelo_base": "Strada", "mes": "2026-12"}); checar("422 para dez/2026", s == 422)
s, _ = post({"marca": "Fiat", "modelo_base": "Inexistente", "mes": "2026-06"}); checar("404 carro inexistente", s == 404)

# 4. carga simultânea
carros = [("Fiat", "Strada"), ("Volkswagen", "Polo"), ("Hyundai", "HB20"), ("Chevrolet", "Onix"), ("Toyota", "Corolla"), ("Jeep", "Compass")]
pedidos = [{"marca": a, "modelo_base": b, "mes": mm} for a, b in carros for mm in ("2026-03", "2026-10", "2026-11")] * 3
with ThreadPoolExecutor(54) as ex: res = list(ex.map(post, pedidos))
checar("54 simultâneas sem erro", all(s == 200 for s, _ in res))
print(f"OK: {ok} | falhas: {falhas}")
sys.exit(1 if falhas else 0)
