# Road selection with graph neural networks (DSG 1:25,000 → 1:100,000)

Code, derived graphs and results for the paper *"Graph Neural Networks for Road Selection in Brazilian Topographic Mapping: Automatic Labels, Network Fragmentation and a Cross-Region Transfer Test"* (Henrique Silva Melo, Universidade de Brasília).

The task is **road selection** in cartographic generalization: decide which segments of a 1:25,000 road network are kept on the derived 1:100,000 map. Labels are obtained automatically from pairs of maps published by the Brazilian Army's Geographic Service Directorate (DSG). Each segment is a node of a graph, and GraphSAGE is compared with an MLP (the same network without edges) and a Random Forest.

- **Training/evaluation:** 25 sheets 1:25,000 in Rio Grande do Sul (RS), 6 regions (1:100,000 sheets), leave-one-region-out.
- **Transfer test:** Caarapó, Mato Grosso do Sul (MS), MI 2722, without MS labels.

## Main results

| | RS bal. acc. | RS AUC | MS bal. acc. | MS AUC |
|---|---|---|---|---|
| Random Forest | 0.865 | 0.944 | **0.805** | 0.875 |
| MLP | 0.865 | 0.945 | 0.786 | 0.872 |
| GraphSAGE | **0.879** | **0.954** | 0.765 | **0.886** |

- In RS, GraphSAGE beats both baselines in all 6 regions (+0.014, region-level exact Wilcoxon p = 0.031); the margin grows as per-segment attributes become poorer.
- GraphSAGE halves the connected components of the selected network (280 vs. 520 and 554; reference 136) by avoiding small islands; a bridging step lowers it to 217 without loss of accuracy.
- In MS, GraphSAGE ranks best but is miscalibrated (it keeps 23% of segments vs. 34.5% in the reference).

## Repository layout

```
src/            labeling and graph construction
  rotular.py      automatic labels: 5 m densification, 50 m tolerance, coverage c (keep >= 0.7, eliminate <= 0.3)
  grafo.py        graph (node = segment, edge = shared endpoint <= 1 m or T-junction) and 19 node attributes
  ms_preparar.py  harmonization and labeling of the MS sheets (older EDGV schema)
  strokes.py      strokes by smallest deflection below an angle (30/45/60 degrees)
notebooks/      run 1 (lab GPU): training, transfer to MS, ablation, adaptation with few labels
scripts/        run 2 (CPU): per-segment predictions and the analyses of the paper
  run_preds.py    GraphSAGE / MLP / Random Forest; CFG=all|T|S|G (attribute groups), ANG=30|45|60
  analise.py      connectivity, bridging, stroke smoothing, risk-coverage, class composition, errors
  analise2.py     bridging sensitivity, pair preservation, axis recall, calibration, recalibration, topology checks
  abl_eval.py     ablation table (attribute groups and stroke angle)
  run_all.sh      runs everything in run 2
data/
  grafo/          RS graph: nos.csv (attributes, label, region, sheet), arestas.csv, nos.gpkg (EPSG:31982), strokes_*.csv
  grafo_ms/       MS graph, same format
results/
  run1/           CSV outputs of the notebooks (5 seeds)
  run2/preds/     per-segment probabilities, <model>_<RS|MS>_<region>_<seed>.npz (node_id, prob)
  run2/preds_abl/ the same for the ablation (3 seeds)
  run2/res/       tables used in the paper
  run2/logs/      training logs (epochs, AUC, time)
```

Region codes: 2970 Canoas, 2971 Gravataí, 2986 Butiá, 2987 Porto Alegre, 2999 Camaquã, 3000 Tapes; 2722 Caarapó (MS).

## Reproducing

```bash
conda env create -f environment.yml      # PyTorch 2.5 + PyTorch Geometric 2.6 (CUDA 12.4); CPU also works
conda activate gnn-vias
bash scripts/run_all.sh                  # run 2: predictions (about 7 h on 2 CPU cores) and analyses
```

Run 1 (Tables of balanced accuracy and AUC, label curve, MS adaptation) comes from `notebooks/treino_graphsage.ipynb`, `notebooks/avaliacao_ms.ipynb` and `notebooks/experimentos_extras.ipynb`, run from the `notebooks/` folder. Set `RAPIDO = True` in the first cell for a quick test. The notebooks and `results/run1` also contain exploratory experiments not reported in the paper (simple rule baselines, DANN, CORAL, MC Dropout). Runs 1 and 2 agree within 0.004 in balanced accuracy and AUC.

Models: GraphSAGE with 3 SAGEConv layers of 128 units, dropout 0.3, no batch normalization, Adam (lr 5e-3, weight decay 5e-4), class-weighted cross-entropy, early stopping on validation AUC (patience 40, up to 300 epochs). The MLP is the same network with an empty edge index. Random Forest: 500 trees, `min_samples_leaf=2`, balanced class weights.

## Source data

The 1:25,000 and 1:100,000 vector maps are distributed by DSG through the BDGEx geoportal (https://bdgex.eb.mil.br). They are not redistributed here; `data/` holds only the graphs derived from them. To rebuild the graphs, download the sheets into `data/25k/<sheet>/` and `data/100k/<MI>/` and run `src/rotular.py` followed by `src/grafo.py`.

## License

Code: MIT (see `LICENSE`). Derived data follow the terms of use of the DSG source maps.
