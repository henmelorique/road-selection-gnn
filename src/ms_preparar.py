"""Prepara as folhas 1:25.000 de Caarapó (MS, MI 2722) no mesmo formato do RS e rotula contra a 1:100.000 nova.
Uso: python ms_preparar.py <pasta_25k> <pasta_100k_nova> <saida.gpkg>
  <pasta_25k>: subpastas por folha (2722-1-SE, 2722-2-SO, 2722-3-NE, 2722-4-NO) com TRA_Trecho_Rodoviario_L / TRA_Arruamento_L
  <pasta_100k_nova>: ROD_Trecho_Rodoviario_L, CBGE_Trecho_Arruamento_L, TRA_Caminho_Carrocavel_L (EDGV 3.0)
Saída: GeoPackage com tipo, REVEST, NRFAIXAS, cov, rotulo, folha, mi='2722' (EPSG:31981), pronto para grafo.py."""
import sys, os, unicodedata, numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
os.environ.setdefault('SHAPE_RESTORE_SHX', 'YES')
P25, P100, SAI = sys.argv[1], sys.argv[2], sys.argv[3]
EPSG = 31981   # UTM 21S

def norm(s):
    if not isinstance(s, str): return ''
    try: s = s.encode('latin1').decode('utf8')      # corrige "carroÃ§Ã¡vel"
    except Exception: pass
    return unicodedata.normalize('NFC', s)

REV = {'Leito natural': 'Sem revestimento (leito natural)', 'Pavimentado': 'Pavimentado',
       'Revestimento primário (solto)': 'Revestimento primário (solto)', 'Desconhecido': None}

partes = []
for folha in sorted(os.listdir(P25)):
    d = os.path.join(P25, folha)
    if not os.path.isdir(d): continue
    for lay in ['TRA_Trecho_Rodoviario_L', 'TRA_Arruamento_L']:
        f = os.path.join(d, lay + '.shp')
        if not os.path.exists(f): continue
        g = gpd.read_file(f)
        if lay == 'TRA_Arruamento_L':
            g['tipo'] = 'Arruamento'
        else:
            t = g['TIPOTRECHO'].map(norm)
            g['tipo'] = np.where(t.str.startswith('Caminho'), 'Caminho carroçável', 'Rodovia')
        g['REVEST'] = g.get('REVESTIMEN', pd.Series(index=g.index, dtype=object)).map(norm).map(REV)
        g['NRFAIXAS'] = pd.to_numeric(g.get('NRFAIXAS'), errors='coerce')
        g['folha'] = folha
        partes.append(g[['tipo', 'REVEST', 'NRFAIXAS', 'folha', 'geometry']].to_crs(4674))
A = gpd.GeoDataFrame(pd.concat(partes, ignore_index=True), crs=4674).to_crs(EPSG)
A = A[A.geometry.notna() & (A.length > 0)].reset_index(drop=True)
A['mi'] = '2722'

# 1:100.000 nova, recortada à área das folhas
B = []
for lay in ['ROD_Trecho_Rodoviario_L', 'CBGE_Trecho_Arruamento_L', 'TRA_Caminho_Carrocavel_L']:
    f = os.path.join(P100, lay + '.shp')
    if os.path.exists(f): B.append(gpd.read_file(f)[['geometry']].to_crs(EPSG))
B = gpd.GeoDataFrame(pd.concat(B, ignore_index=True), crs=EPSG)
B = gpd.clip(B, A.total_bounds.tolist()); B = B[B.length > 0]

def dens(gdf, step=5):
    out, own = [], []
    for i, gg in enumerate(gdf.geometry):
        for p in getattr(gg, 'geoms', [gg]):
            n = max(2, int(p.length / step) + 1)
            out += [p.interpolate(t).coords[0][:2] for t in np.linspace(0, p.length, n)]; own += [i] * n
    return np.array(out), np.array(own)
pa, oa = dens(A); pb, _ = dens(B)
d2, _ = cKDTree(pb).query(pa); d, _ = cKDTree(pa).query(pb)
A['cov'] = pd.Series(d2 < 50).groupby(oa).mean().reindex(range(len(A))).values
A['rotulo'] = np.where(A['cov'] >= 0.7, 1, np.where(A['cov'] <= 0.3, 0, -1))
print(f'25k: {len(A)} trechos, {A.length.sum()/1000:.0f} km | 100k recortada: {B.length.sum()/1000:.0f} km')
print(f'coerência: {np.mean(d < 50):.1%} da 100k a <50 m da 25k, mediana {np.median(d):.1f} m')
for t, x in A.groupby('tipo'):
    print(f'  {t}: n={len(x)} manter {(x.rotulo==1).mean():.0%} eliminar {(x.rotulo==0).mean():.0%} ambíguo {(x.rotulo==-1).mean():.0%}')
A.to_file(SAI); print('salvo', SAI)
