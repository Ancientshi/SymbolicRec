# SymbolicRec

**Three fixed coefficients. Six datasets. No target-domain training.**

SymbolicRec achieved higher AUC than both full-feature DeepFM and DCN-V2 on **Taobao** and **MovieLens 1M**. On the other three chronological benchmarks, it trailed the stronger model by **less than 0.01 AUC**.

One equation turns past feedback from each target dataset into a probability of positive interaction. It combines the overall positive rate $q$ with the user and item lifts $U$ and $I$.

```math
\hat{p} = \sigma\left(\ln\frac{q}{1-q} - 0.03282 + 4.25154 U + 2.38119 I\right)
```

## Results

<table>
<thead>
<tr><th rowspan="2">Metric</th><th rowspan="2" align="left">Dataset</th><th rowspan="2">SymbolicRec<br>Zero-shot</th><th colspan="2">DeepFM</th><th colspan="2">DCN-V2</th></tr>
<tr><th>Full</th><th>IDs only</th><th>Full</th><th>IDs only</th></tr>
</thead>
<tbody>
<tr><th rowspan="6">AUC ↑</th><td>ZhihuRec</td><td align="right">0.63063</td><td align="right">0.61926</td><td align="right">0.56569</td><td align="right"><strong>0.63813</strong></td><td align="right">0.56666</td></tr>
<tr><td>MIND-small</td><td align="right">0.71962</td><td align="right">0.70883</td><td align="right">0.58690</td><td align="right"><strong>0.72666</strong></td><td align="right">0.58686</td></tr>
<tr><td>Taobao</td><td align="right"><strong>0.62248</strong></td><td align="right">0.61829</td><td align="right">0.58469</td><td align="right">0.61767</td><td align="right">0.58507</td></tr>
<tr><td>MovieLens 1M</td><td align="right"><strong>0.81638</strong></td><td align="right">0.81401</td><td align="right">0.80732</td><td align="right">0.81498</td><td align="right">0.80745</td></tr>
<tr><td>MovieLens 100K</td><td align="right">0.74950</td><td align="right"><strong>0.75873</strong></td><td align="right">0.74579</td><td align="right">0.75839</td><td align="right">0.74665</td></tr>
<tr><td>Frappe</td><td align="right">0.91852</td><td align="right"><strong>0.98437</strong></td><td align="right">0.98200</td><td align="right">0.98408</td><td align="right">0.98175</td></tr>
</tbody>
<tbody>
<tr><th rowspan="6">LogLoss ↓</th><td>ZhihuRec</td><td align="right">0.56374</td><td align="right">0.57546</td><td align="right">0.64338</td><td align="right"><strong>0.56178</strong></td><td align="right">0.70177</td></tr>
<tr><td>MIND-small</td><td align="right"><strong>0.15839</strong></td><td align="right">0.16548</td><td align="right">0.18265</td><td align="right">0.15909</td><td align="right">0.18609</td></tr>
<tr><td>Taobao</td><td align="right"><strong>0.19727</strong></td><td align="right">0.20144</td><td align="right">0.20056</td><td align="right">0.19891</td><td align="right">0.20096</td></tr>
<tr><td>MovieLens 1M</td><td align="right">0.43254</td><td align="right">0.42674</td><td align="right">0.43286</td><td align="right"><strong>0.42501</strong></td><td align="right">0.43372</td></tr>
<tr><td>MovieLens 100K</td><td align="right"><strong>0.49845</strong></td><td align="right">0.50469</td><td align="right">0.50620</td><td align="right">0.55794</td><td align="right">0.50821</td></tr>
<tr><td>Frappe</td><td align="right">0.39247</td><td align="right">0.15931</td><td align="right">0.16583</td><td align="right"><strong>0.15842</strong></td><td align="right">0.16783</td></tr>
</tbody>
<tbody>
<tr><th rowspan="6">Sampled<br>NDCG@10 ↑</th><td>ZhihuRec</td><td align="right">0.30636</td><td align="right"><strong>0.32232</strong></td><td align="right">0.09376</td><td align="right">0.31206</td><td align="right">0.08673</td></tr>
<tr><td>MIND-small</td><td align="right">0.39517</td><td align="right">0.38966</td><td align="right">0.07575</td><td align="right"><strong>0.41983</strong></td><td align="right">0.07504</td></tr>
<tr><td>Taobao</td><td align="right">0.16865</td><td align="right">0.17528</td><td align="right">0.09516</td><td align="right"><strong>0.19193</strong></td><td align="right">0.08191</td></tr>
<tr><td>MovieLens 1M</td><td align="right"><strong>0.19448</strong></td><td align="right">0.12890</td><td align="right">0.10228</td><td align="right">0.13537</td><td align="right">0.10489</td></tr>
<tr><td>MovieLens 100K</td><td align="right"><strong>0.20741</strong></td><td align="right">0.19680</td><td align="right">0.18980</td><td align="right">0.19795</td><td align="right">0.18818</td></tr>
<tr><td>Frappe</td><td align="right">0.61704</td><td align="right"><strong>0.79290</strong></td><td align="right">0.77478</td><td align="right">0.79019</td><td align="right">0.77069</td></tr>
</tbody>
</table>

**Bold** marks the best score in each row. [DeepFM](scripts/deepfm.py) and [DCN-V2](scripts/dcnv2.py) use the original [FuxiCTR 1.1.0](https://github.com/recsearch/FuxiCTR/tree/v1.1.0) implementations. We report five-seed means with the full feature set or just user and item IDs. Frappe uses a random split.

<a name="reproduce-the-results"></a>

[Formula](symbolicrec/formula.py) · [Scripts](scripts/) · [Data and commands](DATA.md) · [Results and standard deviations](results/comparison.csv)

**Author** [Yunxiao Shi](https://github.com/Ancientshi) · [Yunxiao.Shi@anu.edu.au](mailto:Yunxiao.Shi@anu.edu.au) · [PolyForm Noncommercial 1.0.0](LICENSE)
