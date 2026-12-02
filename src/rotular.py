import numpy as np, geopandas as gpd, pandas as pd, glob, os, warnings
from shapely.geometry import box
from scipy.spatial import cKDTree
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings('ignore')
D='data/'
Q50={1:(0,1),2:(1,1),3:(0,0),4:(1,0)}; Q25={'NO':(0,1),'NE':(1,1),'SO':(0,0),'SE':(1,0)}
MI0={'2986':(-52,-30.5),'2987':(-51.5,-30.5),'2999':(-52,-31),'3000':(-51.5,-31),'2970':(-51.5,-30),'2971':(-51,-30)}
def bbox(f):
    mi,n,q=f.split('-'); x0,y0=MI0[mi]; a,b=Q50[int(n)]; c,d=Q25[q]
    xa=x0+a*.25+c*.125; ya=y0+b*.25+d*.125; return box(xa,ya,xa+.125,ya+.125)
def dens(gdf,step=5):
    out=[];own=[]
    for i,gg in enumerate(gdf.geometry):
        for p in getattr(gg,"geoms",[gg]):
            n=max(2,int(p.length/step)+1); out+=[p.interpolate(t).coords[0][:2] for t in np.linspace(0,p.length,n)]; own+=[i]*n
    return np.array(out),np.array(own)
cent={mi:gpd.read_file(f'{D}100k/{mi}/TRA_Trecho_Rodoviario_L.shp').to_crs(31982) for mi in MI0}
rows=[];allA=[]
for f in sorted(os.listdir(D+'25k')):
    parts=[]
    for lay,t in [('ROD_Trecho_Rodoviario_L','Rodovia'),('CBGE_Trecho_Arruamento_L','Arruamento'),('TRA_Caminho_Carrocavel_L','Caminho carroçável')]:
        p=f'{D}25k/{f}/{lay}.shp'
        if os.path.exists(p):
            g=gpd.read_file(p); g['tipo']=t
            for c in ['REVEST','NRFAIXAS']:
                if c not in g: g[c]=None
            parts.append(g[['tipo','REVEST','NRFAIXAS','geometry']].to_crs(4674))
    A=gpd.GeoDataFrame(pd.concat(parts,ignore_index=True),crs=4674).to_crs(31982)
    A=A[A.geometry.notna()&(A.length>0)].reset_index(drop=True)
    area=gpd.GeoSeries([bbox(f)],crs=4674).to_crs(31982).iloc[0]
    B=gpd.clip(cent[f[:4]],area); B=B[B.length>0].reset_index(drop=True)
    pa,oa=dens(A)
    if len(B):
        pb,_=dens(B); d,_=cKDTree(pa).query(pb); d2,_=cKDTree(pb).query(pa)
    else: d=np.array([np.nan]); d2=np.full(len(pa),1e9)
    A['cov']=pd.Series(d2<50).groupby(oa).mean().reindex(range(len(A))).values
    A['rotulo']=np.where(A['cov']>=0.7,1,np.where(A['cov']<=0.3,0,-1)); A['folha']=f; A['mi']=f[:4]
    u=A[A.rotulo>=0]; rule=((u.tipo=='Rodovia')&(u.NRFAIXAS.astype(float)==2)).astype(int)
    ba=balanced_accuracy_score(u.rotulo,rule) if u.rotulo.nunique()>1 else np.nan
    km25=A.length.sum()/1000; km100=B.length.sum()/1000
    kept_len=A.length[A.rotulo==1].sum()/1000
    rows.append(dict(folha=f,trechos=len(A),km_25k=round(km25),km_100k=round(km100),razao=round(km100/km25,2),
        corresp50=round(100*np.nanmean(d<50),1) if len(B) else None, dist_med=round(float(np.nanmedian(d)),1) if len(B) else None,
        manter=int((A.rotulo==1).sum()),eliminar=int((A.rotulo==0).sum()),ambiguo=int((A.rotulo==-1).sum()),
        pct_manter=round(100*(A.rotulo==1).mean()),regra_bal_acc=round(ba,2) if ba==ba else None))
    allA.append(A)
R=pd.DataFrame(rows); pd.set_option('display.width',250); print(R.to_string(index=False))
T=gpd.GeoDataFrame(pd.concat(allA,ignore_index=True),crs=31982)
print('\nTOTAL',len(T),'trechos |',round(T.length.sum()/1000),'km |',T.rotulo.value_counts().to_dict())
print(T.groupby('tipo').rotulo.apply(lambda s: f"n={len(s)} manter={(s==1).mean():.0%} elim={(s==0).mean():.0%} amb={(s==-1).mean():.0%}").to_dict())
print(T.groupby('mi').rotulo.apply(lambda s: f"n={len(s)} manter={(s==1).mean():.0%} elim={(s==0).mean():.0%}").to_dict())
u=T[T.rotulo>=0]; rule=((u.tipo=='Rodovia')&(u.NRFAIXAS.astype(float)==2)).astype(int)
print('regra global bal acc',round(balanced_accuracy_score(u.rotulo,rule),3))
print('REVEST valores:',T.REVEST.value_counts(dropna=False).to_dict())
R.to_csv('coerencia_25k_100k.csv',index=False); T.to_file('rs_25k_rotulado.gpkg')
