# Evaluate SymbolicRec

Run from the repository root. Check the archived SymbolicRec scores with the Python standard library.

```sh
python3 verify.py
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
python evaluate.py --datasets 100K --out runs/100k --check

# Run all six targets
python evaluate.py --data data --out runs/all --check
```
