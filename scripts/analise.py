"""Análises do Grupo B sobre as previsões por trecho (preds/*.npz)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data'); RUN2 = os.path.join(ROOT, 'results', 'run2')
import glob, os, numpy as np, pandas as pd, networkx as nx
from sklearn.metrics import balanced_accuracy_score as BA, roc_auc_score as AUC
B = DATA; OUT = f'{RUN2}/res'; os.makedirs(OUT, exist_ok=True)
rs = pd.read_csv(f'{B}/grafo/nos.csv'); ms = pd.read_csv(f'{B}/grafo_ms/nos.csv'); off = len(rs)
ers = pd.read_csv(f'{B}/grafo/arestas.csv'); ems = pd.read_csv(f'{B}/grafo_ms/arestas.csv')
srs = pd.read_csv(f'{B}/grafo/strokes_45.csv'); sms = pd.read_csv(f'{B}/grafo_ms/strokes_45.csv')
ms['node_id'] += off; ems[['src', 'dst']] += off; sms['node_id'] += off; sms['stroke_id'] += off
nos = pd.concat([rs, ms], ignore_index=True).set_index('node_id')
nos['stroke_id'] = pd.concat([srs, sms]).set_index('node_id').stroke_id
E = pd.concat([ers, ems]); G = nx.Graph(); G.add_nodes_from(nos.index); G.add_edges_from(zip(E.src, E.dst))
NOME = {'gnn': 'GraphSAGE', 'mlp': 'MLP', 'rf': 'Random Forest', 'lgbm': 'LightGBM'}
rows = []
for f in glob.glob(f'{RUN2}/preds/*.npz'):
    mod, dom, reg, s = os.path.basename(f)[:-4].split('_'); z = np.load(f)
    rows.append(pd.DataFrame(dict(model=mod, dom=dom, reg=reg, seed=int(s), node_id=z['node_id'], prob=z['prob'])))
P = pd.concat(rows, ignore_index=True)
P = P.join(nos[['rotulo', 'tipo', 'comprimento', 'stroke_id', 'mi']], on='node_id')
P['y'] = P.rotulo.astype(int)

def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any())

# --- pós-processamento ---
def stroke_mean(d):
    w = d.comprimento * d.prob
    return (w.groupby(d.stroke_id).transform('sum') / d.comprimento.groupby(d.stroke_id).transform('sum')).values

def bridge(d, keep, pmin=0.2):
    """Mantém um trecho eliminado se ele liga componentes distintos da rede mantida (prob >= pmin). Uma passada."""
    keep = keep.copy(); ids = d.node_id.values; pos = {n: i for i, n in enumerate(ids)}
    H = nx.Graph(); kept = set(ids[keep]); H.add_nodes_from(kept)
    H.add_edges_from((a, b) for a, b in G.subgraph(ids).edges() if a in kept and b in kept)
    comp = {n: c for c, cc in enumerate(nx.connected_components(H)) for n in cc}
    order = np.argsort(-d.prob.values)
    for i in order:
        if keep[i] or d.prob.values[i] < pmin: continue
        n = ids[i]; cs = {comp[v] for v in G.neighbors(n) if v in comp}
        if len(cs) >= 2:
            keep[i] = True; new = min(cs)
            for v in list(comp):
                if comp[v] in cs: comp[v] = new
            comp[n] = new
    return keep

def conn(d, keep):
    ids = set(d.node_id.values[keep]); H = G.subgraph(ids); L = nos.comprimento
    comps = list(nx.connected_components(H)); tot = L[list(ids)].sum()
    big = max((L[list(c)].sum() for c in comps), default=0)
    ref = set(d.node_id.values[d.y.values == 1]); tp = L[list(ids & ref)].sum()
    return dict(km=tot / 1000, comps=len(comps), largest=big / tot if tot else 0,
                len_recall=tp / L[list(ref)].sum(), len_prec=tp / tot if tot else 0)

R = []; C = []
for (mod, dom, s), d in P.groupby(['model', 'dom', 'seed']):
    d = d.reset_index(drop=True); y = d.y.values; p = d.prob.values
    variants = {'raw': p >= .5}
    ps = stroke_mean(d); variants['stroke'] = ps >= .5
    variants['bridge'] = bridge(d, p >= .5); variants['stroke+bridge'] = bridge(d.assign(prob=ps), ps >= .5)
    for v, k in variants.items():
        regs = d.reg.values
        ba_reg = np.mean([BA(y[regs == r], k[regs == r]) for r in np.unique(regs)])
        row = dict(model=mod, dom=dom, seed=s, variant=v, bal_acc=ba_reg, **conn(d, k))
        if v == 'raw':
            row.update(auc=np.mean([AUC(y[regs == r], p[regs == r]) for r in np.unique(regs)]),
                       brier=np.mean((p - y) ** 2), ece=ece(p, y), mean_p=p.mean(), prev=y.mean(), keep_pred=k.mean())
        if v == 'stroke': row.update(auc=np.mean([AUC(y[regs == r], ps[regs == r]) for r in np.unique(regs)]))
        R.append(row)
    # composição (MS): BA por tipo e reponderada para a composição do RS (21% caminhos)
    if dom == 'MS':
        k = p >= .5; cam = (d.tipo == 'Caminho carroçável').values
        w = np.where(cam, 0.21 / cam.mean(), 0.79 / (~cam).mean())
        C.append(dict(model=mod, seed=s, ba_road=BA(y[~cam], k[~cam]), ba_track=BA(y[cam], k[cam]),
                      ba_reweighted=BA(y, k, sample_weight=w), ba=BA(y, k),
                      keep_pred_road=k[~cam].mean(), keep_pred_track=k[cam].mean()))
# referência
for dom, d in P[(P.model == 'gnn') & (P.seed == 0)].groupby('dom'):
    d = d.reset_index(drop=True); R.append(dict(model='reference', dom=dom, seed=0, variant='ref', **conn(d, d.y.values == 1)))
R = pd.DataFrame(R); R.to_csv(f'{OUT}/resultados_grupo_b.csv', index=False)
pd.DataFrame(C).to_csv(f'{OUT}/composicao_ms.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(R.groupby(['dom', 'model', 'variant']).agg(['mean', 'std']).drop(columns='seed').round(3).to_string())
print(pd.DataFrame(C).groupby('model').agg(['mean', 'std']).drop(columns='seed').round(3))

# --- risco x cobertura (confiança = |p-0.5|) ---
RC = []
for (mod, dom, s), d in P.groupby(['model', 'dom', 'seed']):
    conf = np.abs(d.prob.values - .5); err = ((d.prob.values >= .5) != d.y.values).astype(float)
    o = np.argsort(-conf); e = err[o]; n = len(e); cov = np.arange(1, n + 1) / n; risk = np.cumsum(e) / np.arange(1, n + 1)
    r = dict(model=mod, dom=dom, seed=s, aurc=risk.mean(), err_all=e.mean())
    for c in [.9, .8]:
        m = int(c * n); r[f'err_at_{int(c*100)}'] = e[:m].mean(); r[f'err_caught_{int(100-c*100)}'] = e[m:].sum() / e.sum()
    RC.append(r)
RC = pd.DataFrame(RC); RC.to_csv(f'{OUT}/risco_cobertura.csv', index=False)
print(RC.groupby(['dom', 'model']).mean().drop(columns='seed').round(3))

# --- erros no MS (GraphSAGE, todas as sementes): FN x TP ---
d = P[(P.model == 'gnn') & (P.dom == 'MS')].join(nos[['grau', 'stroke_comp', 'densidade_500m', 'densidade_2km', 'nrfaixas', 'rev_leito', 'betweenness']], on='node_id')
d['k'] = d.prob >= .5
g = {'FN (kept in ref., eliminated)': d[(d.y == 1) & ~d.k], 'TP (correctly kept)': d[(d.y == 1) & d.k], 'TN': d[(d.y == 0) & ~d.k]}
print(pd.DataFrame({k: dict(n=len(v) / 5, road=(v.tipo == 'Rodovia').mean(), natural_surface=v.rev_leito.mean(), lanes2=(v.nrfaixas >= 2).mean(),
                            len_med=v.comprimento.median(), deg_med=v.grau.median(), stroke_km_med=v.stroke_comp.median() / 1000,
                            dens500_med=v.densidade_500m.median(), dens2k_med=v.densidade_2km.median(), betw_med=v.betweenness.median())
                    for k, v in g.items()}).round(3).to_string())
P.to_csv(f'{OUT}/preds.csv.gz', index=False)
