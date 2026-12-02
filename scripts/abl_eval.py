import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data'); RUN2 = os.path.join(ROOT, 'results', 'run2')
import glob, os, sys, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA, roc_auc_score as AUC
B=DATA
rs=pd.read_csv(f'{B}/grafo/nos.csv'); ms=pd.read_csv(f'{B}/grafo_ms/nos.csv'); ms['node_id']+=len(rs)
y=pd.concat([rs,ms]).set_index('node_id').rotulo
R=[]
for d in [f'{RUN2}/preds']+sorted(glob.glob(f'{RUN2}/preds_abl/*')):
    cfg='all_a45' if d.endswith('/preds') else os.path.basename(d)
    for f in glob.glob(f'{d}/*.npz'):
        mod,dom,reg,s=os.path.basename(f)[:-4].split('_')
        if mod=='lgbm' or int(s)>2: continue
        z=np.load(f); yy=y.loc[z['node_id']].values
        R.append(dict(cfg=cfg,model=mod,dom=dom,reg=reg,seed=int(s),ba=BA(yy,z['prob']>=.5),auc=AUC(yy,z['prob'])))
R=pd.DataFrame(R)
n=R.groupby(['cfg','model','dom']).size().rename('n')
m=R.groupby(['cfg','model','dom','seed'])[['ba','auc']].mean().groupby(['cfg','model','dom']).agg(['mean','std']).round(3)
print(pd.concat([m,n],axis=1).to_string())
R.to_csv(f'{RUN2}/res/ablacao_grupos.csv',index=False)
