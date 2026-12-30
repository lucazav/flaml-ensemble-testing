# Tree portfolio results by dataset

[Return to the study](REPORT.md) · [Paired cases](paired.csv)

Scores average seeds within each official fold, then average the folds. Higher ROC AUC is better. Lower log loss and RMSE are better. A missing score indicates an incomplete dataset block. Timing spread is the ratio of the longer to shorter total fit time minus one. The pair compares the hybrid with the local Azure-style vote.

The timing tables show median trial counts and mean seconds per successful fit. The last column counts searches that exceeded the nominal budget before any final refit, independent of the timing corrections applied by the controller.

## Later panel at 1×

| Dataset | Metric | FLAML single | Stack | Azure vote | Hybrid | Pair spread | Four-method spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | rmse | 26.943496 | 27.772382 | 25.418669 | 24.729504 | 0.17% | 0.53% |
| phoneme | roc_auc | 0.927231 | 0.895691 | 0.892561 | 0.937430 | 70.93% | 70.93% |
| diamonds | rmse | 641.349610 | 972.418784 | 645.092625 | 715.300617 | 0.45% | 11.44% |
| elevators | rmse | 0.003455 | 0.003986 | 0.003484 | 0.003433 | 32.77% | 32.91% |
| eucalyptus | log_loss | 0.821163 | 0.853177 | 0.888116 | 0.764804 | 0.22% | 13.75% |
| GesturePhaseSegmentationProcessed | log_loss | 1.119544 | 1.185258 | 1.177895 | 1.106879 | 360.87% | 360.87% |
| PhishingWebsites | roc_auc | 0.987890 | 0.984875 | 0.981953 | 0.990865 | 60.54% | 60.77% |
| jungle_chess_2pcs_raw_endgame_complete | log_loss | 0.416189 | 0.590331 | 0.541136 | 0.472067 | 60.88% | 60.88% |
| bank-marketing | roc_auc | 0.921867 | 0.908985 | 0.920768 | 0.929140 | 120.92% | 121.05% |

The minimum is 9 trials per fit.

| Dataset | Budget (s) | Trials hybrid / vote | Hybrid at minimum | Hybrid search (s) | Hybrid finalization (s) | Vote fit (s) | Hybrid search over budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | 0.40 | 16.0 / 34.0 | 0/30 | 0.312 | 0.089 | 0.400 | 0/30 |
| phoneme | 0.40 | 9.0 / 13.0 | 30/30 | 0.402 | 0.279 | 0.398 | 15/30 |
| diamonds | 2.90 | 10.0 / 28.0 | 11/30 | 2.148 | 0.764 | 2.898 | 0/30 |
| elevators | 1.10 | 9.0 / 22.0 | 29/30 | 1.037 | 0.437 | 1.110 | 8/30 |
| eucalyptus | 0.40 | 9.0 / 16.5 | 24/30 | 0.256 | 0.147 | 0.402 | 0/30 |
| GesturePhaseSegmentationProcessed | 1.50 | 9.0 / 17.5 | 30/30 | 4.558 | 2.359 | 1.501 | 30/30 |
| PhishingWebsites | 0.70 | 9.0 / 14.0 | 30/30 | 0.750 | 0.376 | 0.701 | 23/30 |
| jungle_chess_2pcs_raw_endgame_complete | 1.30 | 9.0 / 19.0 | 30/30 | 1.388 | 0.702 | 1.299 | 19/30 |
| bank-marketing | 2.00 | 9.0 / 17.0 | 30/30 | 2.922 | 1.504 | 2.003 | 30/30 |

## Later panel at 2×

| Dataset | Metric | FLAML single | Stack | Azure vote | Hybrid | Pair spread | Four-method spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | rmse | 25.221064 | 25.216359 | 24.201016 | 24.277679 | 0.15% | 0.40% |
| phoneme | roc_auc | 0.947923 | 0.931616 | 0.926517 | 0.941319 | 0.05% | 0.58% |
| diamonds | rmse | 586.953470 | 730.596505 | 563.874284 | 615.820151 | 0.36% | 0.36% |
| elevators | rmse | 0.002997 | 0.003175 | 0.002867 | 0.003182 | 0.02% | 0.42% |
| eucalyptus | log_loss | 0.843114 | 0.757454 | 0.791430 | 0.754626 | 0.42% | 0.50% |
| GesturePhaseSegmentationProcessed | log_loss | 1.089620 | 1.102826 | 1.064784 | 1.106879 | 131.69% | 131.79% |
| PhishingWebsites | roc_auc | 0.993568 | 0.990391 | 0.989669 | 0.991943 | 0.17% | 0.36% |
| jungle_chess_2pcs_raw_endgame_complete | log_loss | 0.287808 | 0.389776 | 0.338416 | 0.421233 | 0.09% | 0.23% |
| bank-marketing | roc_auc | 0.925527 | 0.918614 | 0.928370 | 0.929183 | 14.28% | 14.38% |

The minimum is 9 trials per fit.

| Dataset | Budget (s) | Trials hybrid / vote | Hybrid at minimum | Hybrid search (s) | Hybrid finalization (s) | Vote fit (s) | Hybrid search over budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | 0.80 | 37.0 / 59.0 | 0/30 | 0.711 | 0.089 | 0.798 | 0/30 |
| phoneme | 0.80 | 12.0 / 25.0 | 6/30 | 0.521 | 0.280 | 0.802 | 0/30 |
| diamonds | 5.80 | 17.0 / 42.5 | 0/30 | 4.369 | 1.440 | 5.789 | 1/30 |
| elevators | 2.20 | 13.0 / 37.0 | 0/30 | 1.677 | 0.520 | 2.198 | 0/30 |
| eucalyptus | 0.80 | 22.0 / 34.0 | 0/30 | 0.624 | 0.176 | 0.797 | 0/30 |
| GesturePhaseSegmentationProcessed | 3.00 | 9.0 / 33.5 | 30/30 | 4.605 | 2.346 | 3.000 | 30/30 |
| PhishingWebsites | 1.40 | 12.0 / 29.0 | 0/30 | 1.015 | 0.383 | 1.395 | 0/30 |
| jungle_chess_2pcs_raw_endgame_complete | 2.60 | 13.0 / 36.0 | 1/30 | 1.922 | 0.677 | 2.602 | 0/30 |
| bank-marketing | 4.00 | 9.0 / 31.0 | 29/30 | 3.013 | 1.559 | 4.001 | 1/30 |

## Later panel at 4×

| Dataset | Metric | FLAML single | Stack | Azure vote | Hybrid | Pair spread | Four-method spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | rmse | 24.292796 | 24.120603 | 23.376385 | 23.706479 | 0.20% | 0.20% |
| phoneme | roc_auc | 0.958289 | 0.954101 | 0.954418 | 0.955712 | 0.07% | 0.33% |
| diamonds | rmse | 560.218393 | 576.355024 | 534.743659 | 550.406547 | 0.01% | 0.66% |
| elevators | rmse | 0.002751 | 0.002751 | 0.002548 | 0.002850 | 0.84% | 0.96% |
| eucalyptus | log_loss | 0.871905 | 0.722946 | 0.734968 | 0.752785 | 0.11% | 0.11% |
| GesturePhaseSegmentationProcessed | log_loss | 0.983432 | 1.016289 | 0.955810 | 1.106483 | 20.92% | 21.14% |
| PhishingWebsites | roc_auc | 0.996630 | 0.996085 | 0.995994 | 0.995191 | 0.06% | 0.09% |
| jungle_chess_2pcs_raw_endgame_complete | log_loss | 0.249638 | 0.303502 | 0.257203 | 0.288004 | 0.03% | 0.54% |
| bank-marketing | roc_auc | 0.932707 | 0.928762 | 0.934071 | 0.932774 | 0.45% | 0.56% |

The minimum is 9 trials per fit.

| Dataset | Budget (s) | Trials hybrid / vote | Hybrid at minimum | Hybrid search (s) | Hybrid finalization (s) | Vote fit (s) | Hybrid search over budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | 1.60 | 62.5 / 94.5 | 0/30 | 1.485 | 0.113 | 1.602 | 0/30 |
| phoneme | 1.60 | 26.0 / 46.0 | 0/30 | 1.249 | 0.356 | 1.604 | 0/30 |
| diamonds | 11.60 | 38.0 / 60.0 | 0/30 | 10.211 | 1.390 | 11.603 | 0/30 |
| elevators | 4.40 | 25.0 / 52.0 | 0/30 | 3.595 | 0.815 | 4.448 | 0/30 |
| eucalyptus | 1.60 | 43.0 / 71.5 | 0/30 | 1.346 | 0.254 | 1.599 | 0/30 |
| GesturePhaseSegmentationProcessed | 6.00 | 9.0 / 48.0 | 29/30 | 4.806 | 2.456 | 6.005 | 5/30 |
| PhishingWebsites | 2.80 | 26.0 / 54.0 | 0/30 | 2.305 | 0.497 | 2.800 | 0/30 |
| jungle_chess_2pcs_raw_endgame_complete | 5.20 | 28.5 / 53.0 | 0/30 | 4.318 | 0.883 | 5.199 | 0/30 |
| bank-marketing | 8.00 | 18.0 / 52.0 | 0/30 | 6.386 | 1.599 | 8.021 | 0/30 |

## Original panel

| Dataset | Metric | FLAML single | Stack | Azure vote | Hybrid | Pair spread | Four-method spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Australian | roc_auc | 0.935850 | 0.925583 | 0.937976 | 0.940895 | 0.24% | 0.39% |
| credit-g | roc_auc | 0.761579 | 0.774913 | 0.764873 | 0.789341 | 0.32% | 0.32% |
| steel-plates-fault | log_loss | 0.574716 | 1.502204 | 0.571053 | 0.531290 | 54.55% | 55.23% |
| vehicle | log_loss | 0.506599 | 0.660443 | 0.531928 | 0.502338 | 0.39% | 0.39% |
| quake | rmse | 0.188525 | 0.188752 | 0.188357 | 0.188274 | 0.47% | 0.63% |
| sensory | rmse | 0.701013 | 0.686979 | 0.685507 | 0.688783 | 0.18% | 0.22% |
| socmob | rmse | 16.460109 | 16.122246 | 15.660684 | 17.060533 | 0.19% | 0.35% |
| space_ga | rmse | 0.116991 | 0.118068 | 0.115924 | 0.117724 | 0.13% | 0.17% |
| wine_quality | rmse | 0.658753 | 0.672069 | 0.658107 | 0.655777 | 0.89% | 1.05% |
| colleges | rmse | 0.148043 | 0.150327 | 0.145583 | 0.148125 | 0.10% | 0.25% |
| abalone | rmse | 2.183212 | 2.167585 | 2.151260 | 2.162572 | 0.20% | 0.30% |
| house_prices_nominal | rmse | 28946.028546 | 29639.366768 | 27718.090214 | 28247.998491 | 0.06% | 0.40% |
| blood-transfusion-service-center | roc_auc | 0.725444 | 0.761981 | 0.747623 | 0.734235 | 0.16% | 0.43% |
| qsar-biodeg | roc_auc | 0.915211 | 0.931898 | 0.917454 | 0.926710 | 3.39% | 3.47% |
| pc4 | roc_auc | 0.926547 | 0.748340 | 0.934846 | 0.942516 | 0.12% | 0.23% |
| cmc | log_loss | 0.904470 | 0.900089 | 0.902791 | 0.899675 | 0.63% | 0.77% |
| car | log_loss | 1.058425 | 0.067922 | 0.162699 | 0.086901 | 0.77% | 0.77% |
| segment | log_loss | 0.223076 | 0.281138 | 0.192669 | 0.186849 | 16.98% | 17.21% |
| kr-vs-kp | roc_auc | 0.999638 | 0.999080 | 0.999134 | 0.998855 | 1.32% | 1.57% |
| first-order-theorem-proving | log_loss | 1.083135 | 1.113143 | 1.056118 | 1.068220 | 0.15% | 0.21% |

The minimum is 18 trials per fit.

| Dataset | Budget (s) | Trials hybrid / vote | Hybrid at minimum | Hybrid search (s) | Hybrid finalization (s) | Vote fit (s) | Hybrid search over budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Australian | 0.80 | 31.5 / 32.5 | 0/30 | 0.599 | 0.204 | 0.801 | 0/30 |
| credit-g | 0.90 | 27.0 / 39.0 | 0/30 | 0.683 | 0.215 | 0.902 | 0/30 |
| steel-plates-fault | 1.30 | 18.0 / 42.5 | 30/30 | 1.553 | 0.466 | 1.306 | 30/30 |
| vehicle | 0.80 | 20.0 / 37.5 | 6/30 | 0.598 | 0.200 | 0.801 | 0/30 |
| quake | 0.80 | 46.0 / 79.5 | 0/30 | 0.694 | 0.110 | 0.801 | 0/30 |
| sensory | 0.80 | 41.0 / 56.0 | 0/30 | 0.726 | 0.075 | 0.799 | 0/30 |
| socmob | 0.90 | 58.5 / 97.5 | 0/30 | 0.831 | 0.072 | 0.901 | 1/30 |
| space_ga | 0.80 | 22.0 / 43.5 | 2/30 | 0.630 | 0.169 | 0.800 | 0/30 |
| wine_quality | 1.40 | 18.0 / 43.0 | 16/30 | 1.077 | 0.326 | 1.415 | 0/30 |
| colleges | 8.10 | 30.0 / 67.0 | 0/30 | 6.964 | 1.156 | 8.112 | 0/30 |
| abalone | 1.60 | 40.0 / 67.0 | 0/30 | 1.389 | 0.213 | 1.605 | 0/30 |
| house_prices_nominal | 2.50 | 35.0 / 64.0 | 0/30 | 2.204 | 0.296 | 2.499 | 2/30 |
| blood-transfusion-service-center | 0.80 | 43.0 / 46.0 | 0/30 | 0.551 | 0.246 | 0.798 | 0/30 |
| qsar-biodeg | 0.80 | 18.0 / 33.0 | 29/30 | 0.630 | 0.197 | 0.800 | 0/30 |
| pc4 | 1.00 | 20.0 / 39.5 | 3/30 | 0.775 | 0.224 | 1.000 | 0/30 |
| cmc | 0.80 | 27.0 / 38.5 | 0/30 | 0.627 | 0.172 | 0.804 | 0/30 |
| car | 0.80 | 28.0 / 33.0 | 0/30 | 0.524 | 0.270 | 0.800 | 0/30 |
| segment | 1.10 | 18.0 / 39.0 | 30/30 | 0.979 | 0.310 | 1.102 | 3/30 |
| kr-vs-kp | 1.60 | 29.5 / 46.0 | 0/30 | 1.165 | 0.455 | 1.598 | 1/30 |
| first-order-theorem-proving | 10.80 | 25.0 / 83.0 | 1/30 | 9.097 | 1.677 | 10.790 | 1/30 |
