# SymbolicRec

**One fixed formula, six target datasets.** SymbolicRec predicts a binary outcome from three pairs of counts. The coefficients were fitted once on KuaiRand, Women, Men and Criteo, with equal weight for each source. This release evaluates the frozen formula on six other datasets.

Here **zero-shot** means no fitting, calibration or model selection on a target dataset. The formula uses historical feedback from that target. An unseen user or item contributes zero until it has a history.

## Results

| Target | Test blocks | Test rows | Queries | AUC ↑ | LogLoss ↓ | NDCG@10 ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| ZhihuRec | 12 | 569,962 | 152,692 | 0.630634 | 0.563735 | 0.306365 |
| MIND-small | 10 | 616,422 | 25,968 | 0.719624 | 0.158391 | 0.395170 |
| Taobao display ads | 10 | 442,182 | 22,633 | 0.622475 | 0.197268 | 0.168652 |
| MovieLens 1M | 5 | 246,338 | 187,610 | 0.816379 | 0.432537 | 0.194484 |
| MovieLens 100K | 5 | 24,288 | 18,295 | 0.749499 | 0.498453 | 0.207406 |
| Frappe | 1 | 28,860 | 9,536 | 0.918524 | 0.392472 | 0.617037 |

[Full-precision summary](results/summary.csv) · [All 43 test blocks and candidate hashes](results/blocks.csv)

Each metric is averaged equally over test blocks within a dataset. The targets cover clicks, binary movie ratings and app use. Frappe uses a random split with sampled negatives. Its scores should be interpreted separately from the chronological evaluations.

## Try the formula

Let $N,H$ count all historical observations and available positives. For a user or item, let $n,h$ be the corresponding counts. At the start of a block, compute

$$
q = \frac{H+0.5}{N+1}, \qquad
L(n,h) = \frac{1}{3}\operatorname{clip}\left(
\operatorname{logit}\left(\frac{h+50q}{n+50}\right)-\operatorname{logit}(q),-3,3\right).
$$

The user and item lifts are $U=L(n_u,h_u)$ and $I=L(n_i,h_i)$. The predicted probability is

$$
\hat p = \sigma\left(\operatorname{logit}(q)-0.03282+4.25154\,U+2.38119\,I\right).
$$

[formula.py](formula.py) uses the full coefficients in [formula.json](formula.json). After installing the dependencies below, try a user with one positive in ten observations and an item with three positives in twenty.

```python
from formula import predict

p = predict(total_n=1000, total_h=50, user_n=10, user_h=1, item_n=20, item_h=3)
print(round(float(p), 6))  # 0.086149
```

## Reproduce the results

Run commands from the repository root. To check that the archived block scores reproduce all six summaries, use only the Python standard library.

```sh
python3 verify.py
```

For a fresh evaluation, use Python 3.11 and install the CPU dependencies. Put the files for the targets you want to run in a local directory named `data/`. The scripts read local files only. Obtain the data from the providers under their respective terms.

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

Each run writes `blocks.csv` and `summary.csv` to the selected output directory. `--check` compares them with the archived results after scoring. It checks block IDs, counts and candidate hashes exactly and each metric to an absolute tolerance of $10^{-12}$. The reference tables remain unchanged.

## Evaluation protocol

- **ZhihuRec** uses the second group of users from the first 2,000,001 impression lines. The reader excludes users in the first group and any incomplete user at the cutoff. It keeps 999,944 impressions in 40 six-hour blocks and scores the final 12. A click enters history only after both the impression and click times have passed.
- **MIND-small** keeps the first 1,499,964 candidate exposures in chronological order, preserving complete requests and seconds. **Taobao** keeps all impressions of users whose SplitMix64 hash is divisible by 20, yielding 1,328,519 rows. Both streams use 32 equal-duration blocks and score the last 10.
- **MovieLens** drops three-star ratings, treats four and five stars as positive and one and two as negative, then forms 15 approximately equal blocks without splitting timestamps. A seeded 5% probe is permanently excluded from the first 10 blocks. The last five blocks are scored in order.
- **Frappe** uses only the 202,027 training examples to compute counts, skips validation and scores the test split once. Only user and app IDs contribute to the score.

For each chronological target, scoring uses only the history available before the current block. Counts are refreshed between blocks. AUC compares positive and negative rows within a block and gives half credit for ties. LogLoss uses natural logarithms.

For sampled NDCG@10, each observed positive forms one query with 99 distinct other items drawn uniformly without replacement from the historical catalog. The random generator starts at seed 42 for each dataset. Only the observed positive is marked relevant. Tied ranks receive their average discount. The baseline and user term are constant within a query, so the positive item coefficient makes ranking depend only on the item lift. Candidate hashes cover the ordered, row-major array of 100 item IDs per query as little-endian 32-bit integers.

## License

SymbolicRec uses the [PolyForm Noncommercial License 1.0.0](LICENSE).

You may study, reuse, modify, and share the code and your adaptations for noncommercial purposes. When sharing any part of the code, include the license text or its [official URL](https://polyformproject.org/licenses/noncommercial/1.0.0) and pass along any required notices.

For commercial use outside the purposes permitted by the license, obtain separate permission from the rights holder.
