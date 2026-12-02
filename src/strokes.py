"""Reconstrói stroke_id (mesma regra de grafo.py: menor deflexão < ANG em cada junção) a partir de nos.gpkg.
Uso: python strokes.py <dir_grafo> [ang_graus]  -> <dir_grafo>/strokes_<ang>.csv (node_id, stroke_id, stroke_comp)"""
import sys, math, numpy as np, pandas as pd, geopandas as gpd
from collections import defaultdict
from scipy.spatial import cKDTree
D = sys.argv[1]; ANG = float(sys.argv[2]) if len(sys.argv) > 2 else 45
T = gpd.read_file(f'{D}/nos.gpkg').sort_values('node_id').reset_index(drop=True); n = len(T)
P = np.array([[*g.coords[0][:2], *g.coords[-1][:2]] for g in T.geometry])
E = np.vstack([P[:, :2], P[:, 2:]]); seg = np.r_[np.arange(n), np.arange(n)]
parent = np.arange(len(E))
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for a, b in cKDTree(E).query_pairs(1.0, output_type='ndarray'):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb
J = np.array([find(i) for i in range(len(E))]); _, J = np.unique(J, return_inverse=True)
def azim(g, fim):
    c = np.asarray(g.coords)[:, :2]; a, b = (c[-1], c[-2]) if fim else (c[0], c[1]); v = b - a
    return math.atan2(v[1], v[0])
sp = np.arange(n)
def f2(i):
    while sp[i] != i: sp[i] = sp[sp[i]]; i = sp[i]
    return i
ends = defaultdict(list)
for k in range(len(E)): ends[J[k]].append((seg[k], k >= n))
for j, lst in ends.items():
    if len(lst) < 2: continue
    ang = [azim(T.geometry.iloc[s], fim) for s, fim in lst]; cand = []
    for a in range(len(lst)):
        for b in range(a + 1, len(lst)):
            if lst[a][0] == lst[b][0]: continue
            d = abs((ang[a] - ang[b] + math.pi) % (2 * math.pi) - math.pi); defl = math.pi - d
            if defl < math.radians(ANG): cand.append((defl, a, b))
    usado = set()
    for defl, a, b in sorted(cand):
        if a in usado or b in usado: continue
        usado |= {a, b}; ra, rb = f2(lst[a][0]), f2(lst[b][0])
        if ra != rb: sp[ra] = rb
st = np.array([f2(i) for i in range(n)]); L = T.geometry.length.values
out = pd.DataFrame(dict(node_id=T.node_id, stroke_id=st, stroke_comp=pd.Series(L).groupby(st).transform('sum').values, stroke_ntrechos=pd.Series(st).groupby(st).transform('size').values))
out.to_csv(f'{D}/strokes_{int(ANG)}.csv', index=False)
ref = pd.read_csv(f'{D}/nos.csv')[['node_id', 'stroke_comp']].merge(out, on='node_id', suffixes=('_orig', ''))
print(D, ANG, 'strokes', out.stroke_id.nunique(), 'match stroke_comp', np.mean(np.isclose(ref.stroke_comp_orig, ref.stroke_comp, rtol=1e-3)).round(4))
