"""Análises do 3º parecer, sobre as previsões da rodada 2 (preds/*.npz)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data'); RUN2 = os.path.join(ROOT, 'results', 'run2')
import glob, os, re, numpy as np, pandas as pd, networkx as nx, geopandas as gpd
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.spatial import cKDTree
B = DATA; OUT = f'{RUN2}/res'; os.makedirs(OUT, exist_ok=True)
rs = pd.read_csv(f'{B}/grafo/nos.csv'); ms = pd.read_csv(f'{B}/grafo_ms/nos.csv'); off = len(rs)
ers = pd.read_csv(f'{B}/grafo/arestas.csv'); ems = pd.read_csv(f'{B}/grafo_ms/arestas.csv')
ms['node_id'] += off; ems[['src', 'dst']] += off
nos = pd.concat([rs, ms], ignore_index=True).set_index('node_id')
G = nx.Graph(); G.add_nodes_from(nos.index); G.add_edges_from(zip(pd.concat([ers, ems]).src, pd.concat([ers, ems]).dst))
rows = []
for f in glob.glob(f'{RUN2}/preds/*.npz'):
    mod, dom, reg, s = os.path.basename(f)[:-4].split('_'); z = np.load(f)
    if mod == 'lgbm': continue
    rows.append(pd.DataFrame(dict(model=mod, dom=dom, reg=reg, seed=int(s), node_id=z['node_id'], prob=z['prob'])))
P = pd.concat(rows, ignore_index=True).join(nos[['rotulo', 'tipo', 'comprimento', 'betweenness', 'folha']], on='node_id')
P['y'] = P.rotulo.astype(int)
L = nos.comprimento

def bridge(ids, prob, keep, pmin):
    keep = keep.copy(); kept = set(ids[keep])
    comp = {n: c for c, cc in enumerate(nx.connected_components(G.subgraph(kept))) for n in cc}
    added = []
    for i in np.argsort(-prob):
        if keep[i] or prob[i] < pmin: continue
        n = ids[i]; cs = {comp[v] for v in G.neighbors(n) if v in comp}
        if len(cs) >= 2:
            keep[i] = True; added.append(i); new = min(cs)
            for v in [v for v, c in comp.items() if c in cs]: comp[v] = new
            comp[n] = new
    return keep, np.array(added, dtype=int)

rng0 = np.random.default_rng(0)
def pair_preservation(ids, y, keep, npairs=3000):
    """Pares de trechos mantidos na referência e ligados na rede de referência: fração que continua ligada na seleção."""
    ref = set(ids[y == 1]); Hr = G.subgraph(ref); comp_r = {n: c for c, cc in enumerate(nx.connected_components(Hr)) for n in cc}
    kept = set(ids[keep]); Hp = G.subgraph(kept); comp_p = {n: c for c, cc in enumerate(nx.connected_components(Hp)) for n in cc}
    big = [list(cc) for cc in nx.connected_components(Hr) if len(cc) > 1]
    w = np.array([L[c].sum() for c in big]); w = w / w.sum(); ok = []
    for _ in range(npairs):
        c = big[rng0.choice(len(big), p=w)]; a, b = rng0.choice(c, 2, replace=False)
        ok.append(a in comp_p and b in comp_p and comp_p[a] == comp_p[b])
    return np.mean(ok)

if os.environ.get('SKIP1') != '1':
    R = []
    for (mod, dom, s), d in P.groupby(['model', 'dom', 'seed']):
        d = d.reset_index(drop=True); ids = d.node_id.values; y = d.y.values; p = d.prob.values; regs = d.reg.values
        q90 = np.quantile(d.betweenness[y == 1], .9); axis = (y == 1) & (d.betweenness.values >= q90)
        for pmin in [None, .05, .1, .2, .3, .4]:
            if pmin is None: k, added = p >= .5, np.array([], int)
            else: k, added = bridge(ids, p, p >= .5, pmin)
            kept = set(ids[k])
            R.append(dict(model=mod, dom=dom, seed=s, floor=pmin if pmin is not None else 0.0, variant='raw' if pmin is None else 'bridge',
                          bal_acc=np.mean([BA(y[regs == r], k[regs == r]) for r in np.unique(regs)]),
                          comps=nx.number_connected_components(G.subgraph(kept)), n_added=len(added),
                          added_keep_share=y[added].mean() if len(added) else np.nan,
                          added_km=L[ids[added]].sum() / 1000 if len(added) else 0,
                          pair_pres=pair_preservation(ids, y, k), axis_recall=k[axis].mean(), keep_share=k.mean(), ref_keep_share=y.mean()))
    R = pd.DataFrame(R); R.to_csv(f'{OUT}/ponte_sensibilidade.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(R.groupby(['dom', 'model', 'variant', 'floor']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())


# --- calibração: diagrama de confiabilidade e ECE com 10/15 bins e massa igual ---
def ece(p, y, nb=10, mass=False):
    if mass: edges = np.quantile(p, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, nb - 1)
    else: b = np.minimum((p * nb).astype(int), nb - 1)
    return sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any())
C = []; REL = []
for (mod, dom, s), d in P.groupby(['model', 'dom', 'seed']):
    p, y = d.prob.values, d.y.values
    C.append(dict(model=mod, dom=dom, seed=s, ece10=ece(p, y), ece15=ece(p, y, 15), ece10_mass=ece(p, y, 10, True), brier=np.mean((p - y) ** 2)))
    b = np.minimum((p * 10).astype(int), 9)
    for k in range(10):
        if (b == k).any(): REL.append(dict(model=mod, dom=dom, seed=s, bin=k, p_mean=p[b == k].mean(), y_mean=y[b == k].mean(), n=(b == k).sum()))
C = pd.DataFrame(C); C.to_csv(f'{OUT}/calibracao.csv', index=False); pd.DataFrame(REL).to_csv(f'{OUT}/confiabilidade.csv', index=False)
print(C.groupby(['dom', 'model']).agg(['mean', 'std']).drop(columns='seed').round(3))

# --- recalibração com poucos rótulos do MS: limiar x Platt x isotônica (mesmas divisões do notebook; 20 sorteios) ---
M = P[P.dom == 'MS']; fol = sorted(M.folha.unique()); div = [(fol[:2], fol[2:]), (fol[2:], fol[:2])]
RC = []
for (mod, s), d in M.groupby(['model', 'seed']):
    for fa, fb in div:
        pool = d[d.folha.isin(fa)]; te = d[d.folha.isin(fb)]
        for frac in [.1, .25, .5]:
            for draw in range(20):
                r = np.random.default_rng(1000 * s + draw); sel = pool.iloc[r.permutation(len(pool))[:int(len(pool) * frac)]]
                if sel.y.nunique() < 2: continue
                cand = np.linspace(.05, .95, 91); thr = cand[np.argmax([BA(sel.y, sel.prob >= t) for t in cand])]
                lg = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4)))
                pl = LogisticRegression().fit(lg(sel.prob.values)[:, None], sel.y).predict_proba(lg(te.prob.values)[:, None])[:, 1]
                iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(sel.prob, sel.y).predict(te.prob)
                prev = sel.y.mean()
                RC.append(dict(model=mod, seed=s, test='+'.join(fb), frac=frac, draw=draw, thr=thr,
                               ba_none=BA(te.y, te.prob >= .5), ba_thr=BA(te.y, te.prob >= thr),
                               ba_platt=BA(te.y, pl >= .5), ba_iso=BA(te.y, iso >= .5),
                               ba_platt_prev=BA(te.y, pl >= prev), ece_none=ece(te.prob.values, te.y.values), ece_platt=ece(pl, te.y.values), ece_iso=ece(iso, te.y.values)))
RC = pd.DataFrame(RC); RC.to_csv(f'{OUT}/recalibracao_ms.csv', index=False)
print(RC.drop(columns=['test']).groupby(['model', 'frac']).agg(['mean', 'std']).drop(columns=['seed', 'draw']).round(3).to_string())

# --- tempos de treino (log da rodada 2) ---
T = [dict(model=m.group(1), dom=m.group(2), sec=int(m.group(3))) for m in re.finditer(r'^(gnn|mlp|rf|lgbm) (RS|MS) \S+ s\d: auc=\S+ (?:ep=\d+ )?(\d+)s', open(f'{RUN2}/logs/log_preds.txt').read(), re.M)]
print(pd.DataFrame(T).groupby('model').sec.agg(['mean', 'median', 'count']).round(0))

# --- qualidade topológica da base (RS e MS): pontas soltas a < 5 m de outro trecho e geometrias duplicadas ---
for d in ['grafo', 'grafo_ms']:
    g = gpd.read_file(f'{B}/{d}/nos.gpkg').sort_values('node_id').reset_index(drop=True)
    ends = [];
    for i, geom in enumerate(g.geometry):
        c = np.asarray(geom.coords)[:, :2]; ends += [(i, *c[0]), (i, *c[-1])]
    E = np.array(ends); tree = cKDTree(E[:, 1:])
    cnt = np.zeros(len(E), int)
    for a, b in tree.query_pairs(1.0): cnt[a] += 1; cnt[b] += 1
    dangling = np.where(cnt == 0)[0]
    sidx = g.sindex; under = 0
    from shapely.geometry import Point
    for k in dangling:
        pt = Point(E[k, 1:]); cand = sidx.query(pt.buffer(5))
        if any(int(E[k, 0]) != j and g.geometry.iloc[j].distance(pt) > 1.0 and g.geometry.iloc[j].distance(pt) < 5 for j in cand): under += 1
    dup = g.geometry.apply(lambda x: x.wkb).duplicated().sum()
    print(d, 'segments', len(g), 'dangling ends', len(dangling), 'within 1-5 m of another segment (possible undershoot)', under, 'duplicates', dup)
