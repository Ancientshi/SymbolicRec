# Evaluate SymbolicRec

Run from the repository root. Check the archived scores for all three models with the Python standard library.

```sh
python3 scripts/verify.py
```

For a fresh evaluation, use Python 3.11. Download the selected datasets under the terms of their providers and place the files in the data directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
```

| Target key | Source | Files directly under `data/` |
|:--|:--|:--|
| `ZhihuRec` | [THUIR ZhihuRec](https://github.com/THUIR/ZhihuRec-Dataset) | `inter_impression.csv.gz` or `inter_impression.csv` |
| `MIND` | [Microsoft News](https://msnews.github.io/) · [archive version](https://huggingface.co/datasets/Recommenders/MIND/tree/2115068f457b577f93a268fffe22373e45727d89) | `MINDsmall_train.zip` containing `behaviors.tsv` |
| `Taobao` | [Tianchi](https://tianchi.aliyun.com/dataset/56) · [copy used here](https://www.kaggle.com/datasets/pavansanagapati/ad-displayclick-data-on-taobaocom) | `raw_sample.csv` or `raw_sample.csv.zip` containing that CSV |
| `1M` | [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) | `ml-1m.zip` |
| `100K` | [GroupLens MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) | `ml-100k.zip` |
| `Frappe` | [NFM fixed split](https://github.com/hexiangnan/neural_factorization_machine/tree/ca2a5d11b929816aa44c6e470e795af144608507/data/frappe) | `frappe.train.libfm` and `frappe.test.libfm` |

```sh
# Run just MovieLens 100K
python scripts/evaluate.py --datasets 100K --out runs/100k --check

# Run all six targets
python scripts/evaluate.py --data data --out runs/all --check
```

## DeepFM and DCN-V2

Both scripts call the original FuxiCTR 1.1.0 [DeepFM](https://github.com/recsearch/FuxiCTR/blob/v1.1.0/fuxictr/pytorch/models/DeepFM.py) and [DCN-V2](https://github.com/recsearch/FuxiCTR/blob/v1.1.0/fuxictr/pytorch/models/DCNv2.py) model classes. The [adapter](symbolicrec/baselines/backend.py) checks and imports the [release wheel](https://pypi.org/project/fuxictr/1.1.0/) directly because its package metadata targets Python 3.6.

Include `news.tsv` in the MIND archive, `pid` in Taobao, and user and movie metadata in the MovieLens archives. For Frappe, also place `frappe.validation.libfm` in `data/`.

```sh
python -m pip install -r requirements-baselines.txt
python -m pip download --no-deps --only-binary=:all: --ignore-requires-python --dest .wheels fuxictr==1.1.0

# All six datasets, full features and IDs only, five seeds
python scripts/deepfm.py --data data
python scripts/dcnv2.py --data data

# One dataset and one input mode
python scripts/deepfm.py --datasets 100K --modes id --out runs/100k-id
python scripts/dcnv2.py --datasets 100K --modes full --out runs/100k-full
```

The scripts use CUDA when available. Each writes checkpoints and block, seed and summary CSVs under its own output directory. The defaults are `runs/deepfm/` and `runs/dcnv2/`. The [archived runs](results/baseline_seeds.csv) and [test blocks](results/baseline_blocks.csv) correspond to the [main table](results/comparison.csv). Training results may vary across devices.
