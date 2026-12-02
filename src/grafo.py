"""Constrói o grafo viário (nó = trecho 1:25.000; aresta = trechos que se tocam) e os atributos.
Entrada: rs_25k_rotulado.gpkg  |  Saída: grafo/nos.csv, grafo/arestas.csv, grafo/nos.gpkg"""
import numpy as np, pandas as pd, geopandas as gpd, networkx as nx, os, math, time
from shapely.ops import linemerge
from shapely.geometry import LineString, MultiLineString
from scipy.spatial import cKDTree
t0=time.time(); 
import sys
ENT=sys.argv[1] if len(sys.argv)>1 else 'rs_25k_rotulado.gpkg'
SAI=sys.argv[2] if len(sys.argv)>2 else 'grafo'
T=gpd.read_file(ENT); CRS=T.crs
# 1) geometrias simples
def simples(g):
    if isinstance(g,MultiLineString):
        m=linemerge(g); return list(m.geoms) if isinstance(m,MultiLineString) else [m]
    return [g]
T['geometry']=T.geometry.apply(simples); T=pd.DataFrame(T).explode('geometry',ignore_index=True)
T=gpd.GeoDataFrame(T,geometry='geometry',crs=CRS); T=T[T.length>0.5].reset_index(drop=True)
n=len(T); print('nós',n)
# 2) extremidades e junções (tolerância 1 m)
P=np.array([[*g.coords[0][:2],*g.coords[-1][:2]] for g in T.geometry])
E=np.vstack([P[:,:2],P[:,2:]]); seg=np.r_[np.arange(n),np.arange(n)]
tree=cKDTree(E); pairs=tree.query_pairs(1.0,output_type='ndarray')
# união de extremidades próximas -> id de junção
parent=np.arange(len(E))
def find(i):
    while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
    return i
for a,b in pairs:
    ra,rb=find(a),find(b)
    if ra!=rb: parent[ra]=rb
J=np.array([find(i) for i in range(len(E))]); _,J=np.unique(J,return_inverse=True)
T['j_ini']=J[:n]; T['j_fim']=J[n:]
# T-junções: extremidade tocando o interior de outro trecho (comum entre camadas)
sidx=T.sindex
from shapely.geometry import Point
extra=[]
grau_j=np.bincount(J)
for k in np.where(grau_j[J]==1)[0]:     # extremidades soltas
    i=seg[k]; p=Point(E[k])
    for c in sidx.query(p.buffer(1.0)):
        if c!=i and T.geometry.iloc[c].distance(p)<1.0: extra.append((i,c))
print('T-junções',len(extra),flush=True)
# 3) arestas do grafo de trechos (line graph)
from collections import defaultdict
por_j=defaultdict(list)
for k,j in enumerate(J): por_j[j].append(seg[k])
ed=set()
for j,ss in por_j.items():
    ss=sorted(set(ss))
    for a in range(len(ss)):
        for b in range(a+1,len(ss)): ed.add((ss[a],ss[b]))
for a,b in extra: ed.add((min(a,b),max(a,b)))
ed=np.array(sorted(ed)); print('arestas',len(ed),flush=True)
deg=np.bincount(ed.ravel(),minlength=n)
# 4) atributos geométricos
L=T.length.values
corda=np.hypot(P[:,2]-P[:,0],P[:,3]-P[:,1])
T['comprimento']=L; T['log_comp']=np.log1p(L)
T['sinuosidade']=np.clip(L/np.maximum(corda,1e-3),1,10)
T['grau']=deg
gj=np.bincount(J,minlength=J.max()+1)
T['grau_ini']=gj[T.j_ini]-1; T['grau_fim']=gj[T.j_fim]-1
tj=np.zeros(n,int)
for a,b in extra: tj[a]+=1
T['ponta_solta']=(((T.grau_ini==0)|(T.grau_fim==0))&(deg<=1)).astype(int)
# 5) strokes (continuidade: menor deflexão < 45° em cada junção)
def azim(g,fim):
    c=np.asarray(g.coords)[:,:2]
    a,b=(c[-1],c[-2]) if fim else (c[0],c[1])
    v=b-a; return math.atan2(v[1],v[0])   # direção saindo da junção
sp=np.arange(n)
def f2(i):
    while sp[i]!=i: sp[i]=sp[sp[i]]; i=sp[i]
    return i
end_lists=defaultdict(list)
for k in range(len(E)): end_lists[J[k]].append((seg[k],k>=n))
for j,lst in end_lists.items():
    if len(lst)<2: continue
    ang=[azim(T.geometry.iloc[s],fim) for s,fim in lst]
    cand=[]
    for a in range(len(lst)):
        for b in range(a+1,len(lst)):
            if lst[a][0]==lst[b][0]: continue
            d=abs((ang[a]-ang[b]+math.pi)%(2*math.pi)-math.pi)   # 180° = continuidade perfeita
            defl=math.pi-d
            if defl<math.radians(45): cand.append((defl,a,b))
    usado=set()
    for defl,a,b in sorted(cand):
        if a in usado or b in usado: continue
        usado|={a,b}; ra,rb=f2(lst[a][0]),f2(lst[b][0])
        if ra!=rb: sp[ra]=rb
st=np.array([f2(i) for i in range(n)]); T['stroke_id']=st
T['stroke_comp']=pd.Series(L).groupby(st).transform('sum').values
print('strokes ok %.0fs'%(time.time()-t0),flush=True); T['stroke_ntrechos']=pd.Series(L).groupby(st).transform('count').values
# 6) densidade viária local (km de via num raio de 500 m do ponto médio)
pts=[];own=[]
for i,g in enumerate(T.geometry):
    m=max(2,int(g.length/25)+1); pts+=[g.interpolate(t).coords[0][:2] for t in np.linspace(0,g.length,m)]
pts=np.array(pts); kt=cKDTree(pts)
mid=np.array([g.interpolate(.5,normalized=True).coords[0][:2] for g in T.geometry])
cnt=kt.query_ball_point(mid,500,return_length=True)
T['densidade_500m']=cnt*25/1000/(math.pi*0.25)       # km/km²
cnt2=kt.query_ball_point(mid,2000,return_length=True)
T['densidade_2km']=cnt2*25/1000/(math.pi*4)
# 7) centralidade: edge betweenness aproximada no grafo primal (junções x trechos), por componente
G=nx.MultiGraph()
for i,(a,b,l) in enumerate(zip(T.j_ini,T.j_fim,L)): G.add_edge(int(a),int(b),key=i,w=float(l))
H=nx.Graph()
for a,b,k,d in G.edges(keys=True,data=True):
    if H.has_edge(a,b) and H[a][b]['w']<=d['w']: continue
    H.add_edge(a,b,w=d['w'],i=k)
# T-junções: liga extremidade solta ao nó mais próximo do trecho tocado
for a,c in extra:
    ja=T.j_ini[a] if T.grau_ini[a]==0 else T.j_fim[a]
    pa=Point(E[a] if T.grau_ini[a]==0 else E[n+a])
    g=T.geometry.iloc[c]; jc=T.j_ini[c] if Point(g.coords[0]).distance(pa)<Point(g.coords[-1]).distance(pa) else T.j_fim[c]
    if ja!=jc and not H.has_edge(ja,jc): H.add_edge(int(ja),int(jc),w=float(pa.distance(Point(g.coords[0]) if jc==T.j_ini[c] else Point(g.coords[-1]))),i=-1)
print('início betweenness %.0fs'%(time.time()-t0),flush=True); bt=np.zeros(n)
rng=np.random.default_rng(0)
for comp in nx.connected_components(H):
    if len(comp)<3: continue
    S=H.subgraph(comp); k=min(200,len(comp)); print(' comp',len(comp),flush=True)
    eb=nx.edge_betweenness_centrality(S,k=k,weight='w',normalized=True,seed=0)
    for (a,b),v in eb.items():
        i=S[a][b]['i']
        if i>=0: bt[i]=v
# trechos paralelos (multigrafo) herdam a centralidade do par
for a,b,k in G.edges(keys=True):
    if bt[k]==0 and H.has_edge(a,b): bt[k]=bt[H[a][b]['i']] if H[a][b]['i']>=0 else 0
T['betweenness']=bt
comp_id={}
for ci,comp in enumerate(nx.connected_components(H)):
    for v in comp: comp_id[v]=ci
T['comp_id']=[comp_id.get(int(a),-1) for a in T.j_ini]
T['comp_tamanho_km']=T.groupby('comp_id').comprimento.transform('sum').values/1000
# 8) cadastro
T['tipo_rodovia']=(T.tipo=='Rodovia').astype(int); T['tipo_caminho']=(T.tipo=='Caminho carroçável').astype(int); T['tipo_arruamento']=(T.tipo=='Arruamento').astype(int)
rv=T.REVEST.fillna('')
T['rev_pavimentado']=rv.str.startswith('Pavimentado').astype(int); T['rev_primario']=rv.str.startswith('Revestimento').astype(int)
T['rev_leito']=rv.str.startswith('Sem revestimento').astype(int); T['rev_desconhecido']=(rv=='').astype(int)
T['nrfaixas']=pd.to_numeric(T.NRFAIXAS,errors='coerce').fillna(0)
# 9) máscaras
T['treinavel']=((T.rotulo>=0)&(T.tipo!='Arruamento')&(T.folha!='2987-2-NO')).astype(int)
T['node_id']=np.arange(n)
feats=['log_comp','sinuosidade','grau','grau_ini','grau_fim','ponta_solta','stroke_comp','stroke_ntrechos','densidade_500m','densidade_2km','betweenness','comp_tamanho_km',
       'tipo_rodovia','tipo_caminho','tipo_arruamento','rev_pavimentado','rev_primario','rev_leito','rev_desconhecido','nrfaixas']
cols=['node_id','folha','mi','tipo','rotulo','cov','treinavel','comprimento']+feats
os.makedirs(SAI,exist_ok=True); T[cols].to_csv(f'{SAI}/nos.csv',index=False)
pd.DataFrame(ed,columns=['src','dst']).to_csv(f'{SAI}/arestas.csv',index=False)
T[cols+['geometry']].to_file(f'{SAI}/nos.gpkg')
print(T[feats].describe().T[['mean','min','max']].round(3))
print('treináveis',T.treinavel.sum(),T[T.treinavel==1].rotulo.value_counts().to_dict(),'| tempo %.0fs'%(time.time()-t0))
