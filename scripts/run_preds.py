"""Run 2: per-segment predictions of GraphSAGE, MLP (same network without edges) and Random Forest.
RS: leave-one-region-out (6 regiões x 5 sementes). MS: modelo treinado no RS inteiro, 5 sementes.
Uso: python run_preds.py <modelos separados por vírgula> [sementes] [regioes]
Saída: preds/<modelo>_<dominio>_<regiao>_<seed>.npz (node_id, prob)"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data'); RUN2 = os.path.join(ROOT, 'results', 'run2')
import os, sys, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2)
BASE = DATA
CFG = os.environ.get('CFG', 'all'); ANG = int(os.environ.get('ANG', '45'))
OUT = f'{RUN2}/preds' if (CFG == 'all' and ANG == 45) else f'{RUN2}/preds_abl/{CFG}_a{ANG}'
os.makedirs(OUT, exist_ok=True)
MODELOS = sys.argv[1].split(',')
SEEDS = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0, 1, 2, 3, 4]
EPOCHS, PATIENCE, HIDDEN, DROPOUT, LR, WD = 300, 40, 128, 0.3, 5e-3, 5e-4
rs = pd.read_csv(f'{BASE}/grafo/nos.csv'); ers = pd.read_csv(f'{BASE}/grafo/arestas.csv')
ms = pd.read_csv(f'{BASE}/grafo_ms/nos.csv'); ems = pd.read_csv(f'{BASE}/grafo_ms/arestas.csv')
if ANG != 45:
    for df, d in [(rs, 'grafo'), (ms, 'grafo_ms')]:
        st = pd.read_csv(f'{BASE}/{d}/strokes_{ANG}.csv').set_index('node_id')
        df['stroke_comp'] = df.node_id.map(st.stroke_comp).values; df['stroke_ntrechos'] = df.node_id.map(st.stroke_ntrechos).values
off = len(rs); ms['node_id'] += off; ems[['src', 'dst']] += off
nos = pd.concat([rs, ms], ignore_index=True); arestas = pd.concat([ers, ems], ignore_index=True)
FEATS = ['log_comp', 'sinuosidade', 'grau', 'grau_ini', 'grau_fim', 'ponta_solta', 'stroke_comp', 'stroke_ntrechos',
         'densidade_500m', 'densidade_2km', 'betweenness',
         'tipo_rodovia', 'tipo_caminho', 'tipo_arruamento', 'rev_pavimentado', 'rev_primario', 'rev_leito', 'rev_desconhecido', 'nrfaixas']
GRUPOS = {'G': ['log_comp', 'sinuosidade'],
          'T': ['grau', 'grau_ini', 'grau_fim', 'ponta_solta', 'stroke_comp', 'stroke_ntrechos', 'densidade_500m', 'densidade_2km', 'betweenness'],
          'S': ['tipo_rodovia', 'tipo_caminho', 'tipo_arruamento', 'rev_pavimentado', 'rev_primario', 'rev_leito', 'rev_desconhecido', 'nrfaixas']}
if CFG != 'all': FEATS = [f for g in CFG for f in GRUPOS[g]]
LOG = ['stroke_comp', 'stroke_ntrechos', 'densidade_500m', 'densidade_2km', 'betweenness', 'grau']
X = nos[FEATS].astype(float).copy()
for c in [c for c in LOG if c in FEATS]: X[c] = np.log1p(X[c] * (1e4 if c == 'betweenness' else 1))
X = X.values.astype(np.float32)
y = nos['rotulo'].values; treinavel = nos['treinavel'].values.astype(bool)
mi = nos['mi'].astype(str).values; folha = nos['folha'].values
eh_ms = mi == '2722'
ei = to_undirected(torch.tensor(arestas[['src', 'dst']].values.T, dtype=torch.long), num_nodes=len(nos))
ei_vazio = torch.empty((2, 0), dtype=torch.long)
REGIOES = ['2970', '2971', '2986', '2987', '2999', '3000']

def particao(teste, seed):
    rng = np.random.default_rng(seed)
    base = treinavel & ~eh_ms
    tr = base & (mi != teste) if teste != '2722' else base.copy()
    te = treinavel & (mi == teste)
    va = np.zeros_like(tr)
    for m in sorted(set(mi[tr])):
        fs = sorted(set(folha[tr & (mi == m)]))
        if len(fs) > 1: va |= tr & (folha == rng.choice(fs))
    return tr & ~va, va, te

def normaliza(teste):
    ref = ~eh_ms & (mi != teste)
    mu, sd = X[ref].mean(0), X[ref].std(0)
    return ((X - mu) / np.maximum(sd, 1e-3)).astype(np.float32)

class SAGE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c1, self.c2, self.c3 = SAGEConv(d, HIDDEN), SAGEConv(HIDDEN, HIDDEN), SAGEConv(HIDDEN, HIDDEN)
        self.cls = nn.Linear(HIDDEN, 2)
    def forward(self, x, e):
        x = F.dropout(F.relu(self.c1(x, e)), DROPOUT, self.training)
        x = F.dropout(F.relu(self.c2(x, e)), DROPOUT, self.training)
        x = F.relu(self.c3(x, e))
        return self.cls(F.dropout(x, DROPOUT, self.training))

def treina(Xn, e, tr, va, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    x = torch.tensor(Xn); yt = torch.tensor(np.where(y < 0, 0, y))
    trm = torch.tensor(tr); w = torch.tensor(tr.sum() / (2 * np.bincount(y[tr], minlength=2)), dtype=torch.float)
    m = SAGE(x.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    melhor, best, sem = -1, None, 0
    for ep in range(EPOCHS):
        m.train(); opt.zero_grad()
        loss = F.cross_entropy(m(x, e)[trm], yt[trm], weight=w); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): pv = F.softmax(m(x, e), 1)[:, 1].numpy()
        auc = roc_auc_score(y[va], pv[va])
        if auc > melhor: melhor, best, sem = auc, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else: sem += 1
        if sem >= PATIENCE: break
    m.load_state_dict(best); m.eval()
    with torch.no_grad(): return F.softmax(m(x, e), 1)[:, 1].numpy(), ep + 1

testes = sys.argv[3].split(',') if len(sys.argv) > 3 else REGIOES + ['2722']
for teste in testes:
    dom = 'MS' if teste == '2722' else 'RS'
    Xn = normaliza(teste if dom == 'RS' else 'nenhuma')
    for s in SEEDS:
        tr, va, te = particao(teste, s)
        for mod in MODELOS:
            f = f'{OUT}/{mod}_{dom}_{teste}_{s}.npz'
            if os.path.exists(f): continue
            t0 = time.time(); extra = ''
            if mod == 'gnn': p, ep = treina(Xn, ei, tr, va, s); extra = f'ep={ep}'
            elif mod == 'mlp': p, ep = treina(Xn, ei_vazio, tr, va, s); extra = f'ep={ep}'
            elif mod == 'rf':
                rf = RandomForestClassifier(500, min_samples_leaf=2, class_weight='balanced', n_jobs=2, random_state=s).fit(X[tr], y[tr])
                p = np.zeros(len(y)); p[te] = rf.predict_proba(X[te])[:, 1]
            elif mod == 'lgbm':
                import lightgbm as lgb
                trv = tr | va
                g = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight='balanced',
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s, n_jobs=2, verbose=-1)
                g.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric='auc', callbacks=[lgb.early_stopping(50, verbose=False)])
                p = np.zeros(len(y)); p[te] = g.predict_proba(X[te])[:, 1]
            np.savez(f, node_id=np.where(te)[0], prob=p[te].astype(np.float32))
            print(f'{mod} {dom} {teste} s{s}: auc={roc_auc_score(y[te], p[te]):.3f} {extra} {time.time()-t0:.0f}s', flush=True)
