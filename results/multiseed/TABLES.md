# Timed benchmark tables

[Study findings](REPORT.md) · [Paired records](paired.csv) · [Protocol](../../benchmarks/TIME_PROTOCOL.md)

## Outer test scores

Each cell is the mean across ten official folds after averaging the three search seeds per fold. Positive deltas favor the vote against the indicated control. Bold indicates the best of the three independent fits. Auto is a secondary rule within the Vote fit.

| Dataset | Metric | FLAML | Stack | Vote | Auto | Δ vs FLAML | Δ vs Stack | Auto chose vote |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [Australian](https://www.openml.org/t/146818) | AUC ↑ | 0.931944 | 0.924926 | **0.936608** | 0.936608 | +0.004664 | +0.011682 | 30/30 |
| [blood-transfusion-service-center](https://www.openml.org/t/359955) | AUC ↑ | 0.725666 | **0.760752** | 0.747339 | 0.747236 | +0.021673 | -0.013413 | 29/30 |
| [cmc](https://www.openml.org/t/359959) | Log loss ↓ | 0.904130 | **0.901816** | 0.903865 | 0.903898 | +0.000265 | -0.002048 | 23/30 |
| [car](https://www.openml.org/t/359960) | Log loss ↓ | 0.812761 | **0.126379** | 0.190633 | 0.190589 | +0.622128 | -0.064254 | 16/30 |
| [quake](https://www.openml.org/t/359930) | RMSE ↓ | 0.188466 | 0.188812 | **0.188358** | 0.188364 | +0.000109 | +0.000454 | 28/30 |
| [sensory](https://www.openml.org/t/359931) | RMSE ↓ | 0.705800 | 0.688330 | **0.685796** | 0.685796 | +0.020004 | +0.002534 | 30/30 |
| [space_ga](https://www.openml.org/t/359933) | RMSE ↓ | 0.119313 | 0.118105 | **0.117057** | 0.117057 | +0.002256 | +0.001048 | 30/30 |
| [wine_quality](https://www.openml.org/t/359935) | RMSE ↓ | 0.666528 | 0.675275 | **0.661028** | 0.661028 | +0.005500 | +0.014247 | 30/30 |
| [credit-g](https://www.openml.org/t/168757) | AUC ↑ | 0.753762 | **0.768579** | 0.765532 | 0.765532 | +0.011770 | -0.003048 | 30/30 |
| [qsar-biodeg](https://www.openml.org/t/359956) | AUC ↑ | 0.915163 | **0.931437** | 0.915596 | 0.915807 | +0.000433 | -0.015841 | 28/30 |
| [pc4](https://www.openml.org/t/359958) | AUC ↑ | 0.925084 | 0.749020 | **0.934866** | 0.934844 | +0.009782 | +0.185846 | 29/30 |
| [kr-vs-kp](https://www.openml.org/t/359965) | AUC ↑ | **0.999449** | 0.998807 | 0.998759 | 0.998805 | -0.000690 | -0.000048 | 24/30 |
| [vehicle](https://www.openml.org/t/190146) | Log loss ↓ | **0.530359** | 0.673128 | 0.540177 | 0.540177 | -0.009818 | +0.132951 | 28/30 |
| [steel-plates-fault](https://www.openml.org/t/168784) | Log loss ↓ | 0.585583 | 1.502307 | **0.581084** | 0.581323 | +0.004499 | +0.921223 | 29/30 |
| [segment](https://www.openml.org/t/359963) | Log loss ↓ | 0.239206 | 0.289383 | **0.210781** | 0.210781 | +0.028425 | +0.078602 | 29/30 |
| [first-order-theorem-proving](https://www.openml.org/t/359969) | Log loss ↓ | 1.087030 | 1.119350 | **1.061641** | 1.061641 | +0.025389 | +0.057710 | 30/30 |
| [socmob](https://www.openml.org/t/359932) | RMSE ↓ | 16.517619 | **16.113542** | 16.263212 | 16.263212 | +0.254407 | -0.149671 | 30/30 |
| [house_prices_nominal](https://www.openml.org/t/359951) | RMSE ↓ | 30053.451377 | 29983.932806 | **28261.371574** | 28261.371574 | +1792.079803 | +1722.561232 | 30/30 |
| [abalone](https://www.openml.org/t/359944) | RMSE ↓ | 2.189979 | 2.172396 | **2.154895** | 2.155142 | +0.035084 | +0.017501 | 29/30 |
| [colleges](https://www.openml.org/t/359942) | RMSE ↓ | 0.148586 | 0.152117 | **0.146494** | 0.146494 | +0.002092 | +0.005623 | 30/30 |

## Paired comparisons

Counts are wins / ties / losses for the first method. The tolerance is 1e-10. The 5% column keeps datasets where the largest measured total is within 5% of the smallest. The last column counts individual fold and seed combinations.

| Comparison | Tasks | Within 5% | Folds after averaging seeds | Individual pairs |
|---|---:|---:|---:|---:|
| Vote vs FLAML | 18/0/2 | 18/0/2 | 132/2/66 | 370/11/219 |
| Stack vs FLAML | 10/0/10 | 10/0/10 | 80/1/119 | 255/7/338 |
| Vote vs Stack | 13/0/7 | 13/0/7 | 135/2/63 | 386/9/205 |
| Auto vs FLAML | 18/0/2 | 18/0/2 | 133/1/66 | 363/21/216 |
| Auto vs Stack | 13/0/7 | 13/0/7 | 135/3/62 | 388/10/202 |

## Wins / ties / losses across task means

| Subset | Vote vs FLAML | Stack vs FLAML | Vote vs Stack | Auto vs FLAML | Auto vs Stack |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 15/0/5 | 10/0/10 | 15/0/5 | 15/0/5 | 15/0/5 |
| Seed 137 | 11/0/9 | 5/0/15 | 15/0/5 | 11/0/9 | 15/0/5 |
| Seed 2026 | 18/0/2 | 11/0/9 | 11/0/9 | 18/0/2 | 11/0/9 |
| AUC ↑ | 5/0/1 | 3/0/3 | 2/0/4 | 5/0/1 | 2/0/4 |
| Log loss ↓ | 5/0/1 | 2/0/4 | 4/0/2 | 5/0/1 | 4/0/2 |
| RMSE ↓ | 8/0/0 | 5/0/3 | 7/0/1 | 8/0/0 | 7/0/1 |

## Compute and completed trials

Targets and actuals are total elapsed fit seconds for 30 fits of each method. Spread is the slowest divided by the fastest minus one. Trial counts are means per fit.

| Dataset | Target | FLAML | Stack | Vote | Spread | FLAML trials | Stack trials | Vote trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Australian | 24.00 | 23.99 | 23.98 | 24.05 | 0.29% | 58.9 | 43.4 | 30.5 |
| blood-transfusion-service-center | 24.00 | 23.99 | 23.97 | 24.09 | 0.49% | 86.3 | 75.4 | 39.0 |
| cmc | 24.00 | 24.00 | 23.99 | 24.04 | 0.21% | 55.5 | 44.5 | 32.8 |
| car | 24.00 | 24.00 | 24.25 | 23.87 | 1.59% | 54.9 | 26.9 | 29.0 |
| quake | 24.00 | 24.00 | 24.00 | 24.01 | 0.04% | 84.2 | 71.0 | 67.6 |
| sensory | 24.00 | 23.99 | 24.02 | 24.01 | 0.09% | 72.5 | 54.9 | 58.1 |
| space_ga | 24.00 | 24.00 | 23.93 | 23.99 | 0.29% | 52.9 | 39.3 | 43.7 |
| wine_quality | 42.00 | 42.22 | 42.08 | 42.15 | 0.35% | 49.8 | 35.4 | 42.6 |
| credit-g | 27.00 | 27.01 | 27.01 | 27.00 | 0.06% | 54.1 | 27.8 | 30.7 |
| qsar-biodeg | 24.00 | 24.00 | 23.98 | 24.00 | 0.09% | 55.6 | 40.2 | 28.9 |
| pc4 | 30.00 | 29.98 | 30.03 | 29.95 | 0.26% | 57.3 | 44.0 | 31.1 |
| kr-vs-kp | 48.00 | 48.00 | 48.39 | 48.12 | 0.82% | 63.0 | 45.8 | 42.5 |
| vehicle | 24.00 | 24.00 | 24.01 | 24.05 | 0.21% | 63.5 | 46.9 | 33.1 |
| steel-plates-fault | 39.00 | 38.99 | 39.04 | 39.02 | 0.14% | 57.7 | 42.1 | 35.6 |
| segment | 33.00 | 32.98 | 33.04 | 33.02 | 0.18% | 54.4 | 41.3 | 32.6 |
| first-order-theorem-proving | 324.00 | 323.78 | 323.22 | 323.95 | 0.23% | 84.4 | 65.6 | 76.5 |
| socmob | 27.00 | 27.00 | 26.99 | 26.97 | 0.09% | 87.4 | 61.7 | 76.6 |
| house_prices_nominal | 75.00 | 74.98 | 75.35 | 75.01 | 0.49% | 61.7 | 36.1 | 55.7 |
| abalone | 48.00 | 48.05 | 48.29 | 48.18 | 0.49% | 77.2 | 44.6 | 62.2 |
| colleges | 243.00 | 243.05 | 242.44 | 243.63 | 0.49% | 70.4 | 42.1 | 63.2 |
| **All** | 1152.00 | 1152.04 | 1152.01 | 1153.09 | 0.09% | 65.1 | 46.5 | 45.6 |

## Time by search seed

Each cell sums the training seconds of one method under that seed. Each time account covers all seeds for one dataset, so the columns can differ within a single row.

| Seed | FLAML | Stack | Vote |
|---|---:|---:|---:|
| 42 | 387.06 | 354.90 | 393.04 |
| 137 | 401.18 | 449.09 | 382.62 |
| 2026 | 363.81 | 348.02 | 377.43 |

## Variability across seeds

Each entry is the sample standard deviation of the three per-seed test means, in the task's metric. The same test folds recur across seeds. This quantity is descriptive.

| Dataset | FLAML | Stack | Vote | Auto |
|---|---:|---:|---:|---:|
| Australian | 0.003423 | 0.000956 | 0.001397 | 0.001397 |
| blood-transfusion-service-center | 0.005165 | 0.000805 | 0.002920 | 0.002766 |
| cmc | 0.003105 | 0.001773 | 0.002901 | 0.002720 |
| car | 1.161715 | 0.020389 | 0.041535 | 0.041550 |
| quake | 0.000539 | 0.000111 | 0.000087 | 0.000092 |
| sensory | 0.008468 | 0.003897 | 0.006725 | 0.006725 |
| space_ga | 0.003969 | 0.007010 | 0.001527 | 0.001527 |
| wine_quality | 0.013093 | 0.011387 | 0.011175 | 0.011175 |
| credit-g | 0.013526 | 0.007029 | 0.006145 | 0.006145 |
| qsar-biodeg | 0.009605 | 0.000264 | 0.001305 | 0.001064 |
| pc4 | 0.007295 | 0.008741 | 0.000515 | 0.000479 |
| kr-vs-kp | 0.000102 | 0.000564 | 0.000526 | 0.000584 |
| vehicle | 0.048621 | 0.009668 | 0.026273 | 0.026273 |
| steel-plates-fault | 0.018248 | 0.000288 | 0.023965 | 0.024377 |
| segment | 0.046441 | 0.015752 | 0.024540 | 0.024540 |
| first-order-theorem-proving | 0.015577 | 0.008217 | 0.007927 | 0.007927 |
| socmob | 0.207268 | 0.929105 | 0.784534 | 0.784534 |
| house_prices_nominal | 447.624284 | 567.826267 | 897.817068 | 897.817068 |
| abalone | 0.014437 | 0.011408 | 0.013123 | 0.013450 |
| colleges | 0.001141 | 0.001561 | 0.001418 | 0.001418 |

## Effect of combining models within the same search

Shared winner is the single winner from the Vote fit. Its search had to leave time for selection and extra refits. Positive differences favor the first method. This exploratory comparison separates the change from combining models and the change in the underlying search.

| Dataset | Shared winner | Vote vs shared winner | Shared winner vs FLAML |
|---|---:|---:|---:|
| Australian | 0.927497 | +0.009111 | -0.004447 |
| blood-transfusion-service-center | 0.726494 | +0.020844 | +0.000828 |
| cmc | 0.905170 | +0.001306 | -0.001040 |
| car | 0.197324 | +0.006691 | +0.615437 |
| quake | 0.188692 | +0.000334 | -0.000225 |
| sensory | 0.702353 | +0.016557 | +0.003447 |
| space_ga | 0.122310 | +0.005253 | -0.002997 |
| wine_quality | 0.676721 | +0.015693 | -0.010193 |
| credit-g | 0.739738 | +0.025794 | -0.014024 |
| qsar-biodeg | 0.910926 | +0.004669 | -0.004237 |
| pc4 | 0.923780 | +0.011085 | -0.001303 |
| kr-vs-kp | 0.998563 | +0.000196 | -0.000886 |
| vehicle | 0.578304 | +0.038128 | -0.047946 |
| steel-plates-fault | 0.603994 | +0.022910 | -0.018411 |
| segment | 0.233292 | +0.022511 | +0.005914 |
| first-order-theorem-proving | 1.095175 | +0.033534 | -0.008145 |
| socmob | 16.767615 | +0.504403 | -0.249996 |
| house_prices_nominal | 30641.263202 | +2379.891628 | -587.811824 |
| abalone | 2.204139 | +0.049244 | -0.014159 |
| colleges | 0.149829 | +0.003335 | -0.001243 |
