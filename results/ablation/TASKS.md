# Task-level FLAML ablation effects

Values are absolute AUC changes or relative loss reductions. When reference loss is zero, the number marked abs. is an absolute loss reduction. A dash indicates missing coverage for that contrast. The eight factorial effects use CFO with azure15 as their common loss denominator. [Report](REPORT.md) · [Numeric summary](summary.json)

## 15 completed trials

### Mean outer scores

Higher AUC and lower losses are better. Each column identifies the starting prefix and the selector. The last column is a secondary comparison.

| Panel | Task | Metric | CFO azure15 | 3 azure15 | CFO cap15 | 3 cap15 | 15 cap15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| later | Moneyball | RMSE | 28.106529 | 24.858741 | 28.095783 | 24.841693 | 24.088610 |
| later | phoneme | AUC | 0.906511 | 0.944791 | 0.906731 | 0.944678 | 0.944141 |
| later | diamonds | RMSE | 823.137884 | 650.171323 | 823.137884 | 650.171323 | 618.917634 |
| later | elevators | RMSE | 0.003807 | 0.003187 | 0.003807 | 0.003186 | 0.002909 |
| later | eucalyptus | Log loss | 0.901416 | 0.746882 | 0.901180 | 0.764994 | 0.728463 |
| later | GesturePhaseSegmentationProcessed | Log loss | 1.177329 | 0.993031 | 1.175748 | 0.991483 | 0.967061 |
| later | PhishingWebsites | AUC | 0.983512 | 0.992385 | 0.983510 | 0.992300 | 0.992462 |
| later | jungle_chess_2pcs_raw_endgame_complete | Log loss | 0.550492 | 0.363995 | 0.550492 | 0.363995 | 0.375594 |
| later | bank-marketing | AUC | 0.919656 | 0.932664 | 0.919077 | 0.932752 | 0.933118 |
| original | Australian | AUC | 0.935341 | 0.943788 | 0.933716 | 0.942855 | 0.939488 |
| original | credit-g | AUC | 0.760722 | 0.789508 | 0.755683 | 0.790881 | 0.789119 |
| original | steel-plates-fault | Log loss | 0.732830 | 0.561835 | 0.732639 | 0.562010 | 0.499110 |
| original | vehicle | Log loss | 0.657018 | 0.507145 | 0.657018 | 0.508553 | 0.458246 |
| original | quake | RMSE | 0.188603 | 0.188389 | 0.188697 | 0.188417 | 0.188177 |
| original | sensory | RMSE | 0.725150 | 0.690601 | 0.725427 | 0.692454 | 0.682588 |
| original | socmob | RMSE | 23.261591 | 21.064024 | 23.199938 | 20.966635 | 18.857090 |
| original | space_ga | RMSE | 0.128827 | 0.120481 | 0.128731 | 0.120276 | 0.114305 |
| original | wine_quality | RMSE | 0.712118 | 0.675563 | 0.711260 | 0.673969 | 0.664438 |
| original | colleges | RMSE | 0.161313 | 0.153042 | 0.161032 | 0.152638 | 0.148311 |
| original | abalone | RMSE | 2.242608 | 2.169515 | 2.241578 | 2.169889 | 2.159629 |
| original | house_prices_nominal | RMSE | 34679.530398 | 29037.064924 | 34718.960709 | 28981.740483 | 27257.814433 |
| original | blood-transfusion-service-center | AUC | 0.749382 | 0.738185 | 0.745002 | 0.737228 | 0.745964 |
| original | qsar-biodeg | AUC | 0.904297 | 0.929373 | 0.902332 | 0.926187 | 0.929396 |
| original | pc4 | AUC | 0.928589 | 0.947590 | 0.929515 | 0.943669 | 0.942914 |
| original | cmc | Log loss | 0.923624 | 0.899324 | 0.922294 | 0.900708 | 0.897694 |
| original | car | Log loss | 0.289295 | 0.074292 | 0.289295 | 0.073848 | 0.120733 |
| original | segment | Log loss | 0.320656 | 0.198689 | 0.320656 | 0.199447 | 0.177602 |
| original | kr-vs-kp | AUC | 0.994044 | 0.999421 | 0.994576 | 0.998781 | 0.998814 |
| original | first-order-theorem-proving | Log loss | 1.292092 | 1.102373 | 1.289940 | 1.102285 | 1.095293 |

### Paired effects

| Panel | Task ID | Task | Metric | Overall | Portfolio at Azure | Portfolio at cap | Selector at CFO | Selector at prefix 3 | Portfolio main | Selector main | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| later | 167210 | Moneyball | RMSE | +11.616% | +11.555% | +11.578% | +0.038% | +0.061% | +11.566% | +0.049% | +0.022% |
| later | 168350 | phoneme | AUC | +0.0381677 | +0.0382805 | +0.0379478 | +0.000219914 | -0.000112756 | +0.0381141 | +5.35791e-05 | -0.000332669 |
| later | 233211 | diamonds | RMSE | +21.013% | +21.013% | +21.013% | 0.000% | 0.000% | +21.013% | 0.000% | 0.000% |
| later | 359936 | elevators | RMSE | +16.317% | +16.284% | +16.317% | 0.000% | +0.032% | +16.300% | +0.016% | +0.032% |
| later | 359954 | eucalyptus | Log loss | +15.134% | +17.144% | +15.108% | +0.026% | -2.009% | +16.126% | -0.992% | -2.035% |
| later | 359970 | GesturePhaseSegmentationProcessed | Log loss | +15.785% | +15.654% | +15.651% | +0.134% | +0.131% | +15.653% | +0.133% | -0.003% |
| later | 359971 | PhishingWebsites | AUC | +0.00878822 | +0.00887281 | +0.00879032 | -2.09401e-06 | -8.45857e-05 | +0.00883156 | -4.33399e-05 | -8.24917e-05 |
| later | 359981 | jungle_chess_2pcs_raw_endgame_complete | Log loss | +33.878% | +33.878% | +33.878% | 0.000% | 0.000% | +33.878% | 0.000% | 0.000% |
| later | 359982 | bank-marketing | AUC | +0.0130959 | +0.0130074 | +0.0136754 | -0.000579507 | +8.84936e-05 | +0.0133414 | -0.000245507 | +0.000668001 |
| original | 146818 | Australian | AUC | +0.00751346 | +0.00844695 | +0.00913925 | -0.00162579 | -0.000933496 | +0.0087931 | -0.00127964 | +0.000692298 |
| original | 168757 | credit-g | AUC | +0.0301587 | +0.0287857 | +0.0351984 | -0.00503968 | +0.00137302 | +0.0319921 | -0.00183333 | +0.0064127 |
| original | 168784 | steel-plates-fault | Log loss | +23.310% | +23.333% | +23.284% | +0.026% | -0.024% | +23.308% | +0.001% | -0.050% |
| original | 190146 | vehicle | Log loss | +22.597% | +22.811% | +22.597% | 0.000% | -0.214% | +22.704% | -0.107% | -0.214% |
| original | 359930 | quake | RMSE | +0.098% | +0.114% | +0.148% | -0.050% | -0.015% | +0.131% | -0.032% | +0.034% |
| original | 359931 | sensory | RMSE | +4.509% | +4.764% | +4.547% | -0.038% | -0.256% | +4.656% | -0.147% | -0.217% |
| original | 359932 | socmob | RMSE | +9.866% | +9.447% | +9.601% | +0.265% | +0.419% | +9.524% | +0.342% | +0.154% |
| original | 359933 | space_ga | RMSE | +6.637% | +6.478% | +6.563% | +0.074% | +0.159% | +6.520% | +0.117% | +0.085% |
| original | 359935 | wine_quality | RMSE | +5.357% | +5.133% | +5.237% | +0.120% | +0.224% | +5.185% | +0.172% | +0.103% |
| original | 359942 | colleges | RMSE | +5.377% | +5.127% | +5.203% | +0.174% | +0.250% | +5.165% | +0.212% | +0.076% |
| original | 359944 | abalone | RMSE | +3.243% | +3.259% | +3.197% | +0.046% | -0.017% | +3.228% | +0.015% | -0.063% |
| original | 359951 | house_prices_nominal | RMSE | +16.430% | +16.270% | +16.544% | -0.114% | +0.160% | +16.407% | +0.023% | +0.273% |
| original | 359955 | blood-transfusion-service-center | AUC | -0.0121536 | -0.0111971 | -0.00777434 | -0.00437928 | -0.000956503 | -0.00948572 | -0.00266789 | +0.00342277 |
| original | 359956 | qsar-biodeg | AUC | +0.0218904 | +0.025076 | +0.0238554 | -0.00196498 | -0.00318561 | +0.0244657 | -0.0025753 | -0.00122063 |
| original | 359958 | pc4 | AUC | +0.0150795 | +0.0190006 | +0.014154 | +0.0009255 | -0.00392114 | +0.0165773 | -0.00149782 | -0.00484664 |
| original | 359959 | cmc | Log loss | +2.481% | +2.631% | +2.337% | +0.144% | -0.150% | +2.484% | -0.003% | -0.294% |
| original | 359960 | car | Log loss | +74.473% | +74.319% | +74.473% | 0.000% | +0.154% | +74.396% | +0.077% | +0.154% |
| original | 359963 | segment | Log loss | +37.800% | +38.037% | +37.800% | 0.000% | -0.236% | +37.918% | -0.118% | -0.236% |
| original | 359965 | kr-vs-kp | AUC | +0.00473745 | +0.00537727 | +0.00420568 | +0.00053177 | -0.000639821 | +0.00479148 | -5.40258e-05 | -0.00117159 |
| original | 359969 | first-order-theorem-proving | Log loss | +14.690% | +14.683% | +14.523% | +0.167% | +0.007% | +14.603% | +0.087% | -0.160% |

## 30 completed trials

### Mean outer scores

Higher AUC and lower losses are better. Each column identifies the starting prefix and the selector. The last column is a secondary comparison.

| Panel | Task | Metric | CFO azure15 | 3 azure15 | CFO cap15 | 3 cap15 | 15 cap15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| later | Moneyball | RMSE | 25.542895 | 24.211485 | 25.763617 | 24.363423 | 22.754742 |
| later | phoneme | AUC | 0.931442 | 0.960270 | 0.932157 | 0.960245 | 0.961617 |
| later | diamonds | RMSE | 635.800641 | 554.021277 | 636.111233 | 556.283232 | 535.553323 |
| later | elevators | RMSE | 0.003245 | 0.002756 | 0.003248 | 0.002753 | 0.002244 |
| later | eucalyptus | Log loss | 0.802472 | 0.749634 | 0.802537 | 0.769718 | 0.714047 |
| later | GesturePhaseSegmentationProcessed | Log loss | 1.079986 | 0.885966 | 1.079110 | 0.885607 | 0.808450 |
| later | PhishingWebsites | AUC | 0.990107 | 0.996625 | 0.990222 | 0.996541 | 0.996926 |
| later | jungle_chess_2pcs_raw_endgame_complete | Log loss | 0.407181 | 0.278608 | 0.406686 | 0.278231 | 0.252511 |
| later | bank-marketing | AUC | 0.928079 | 0.935973 | 0.927375 | 0.935642 | 0.937948 |
| original | Australian | AUC | 0.936978 | 0.943039 | 0.934949 | 0.940682 | 0.938944 |
| original | credit-g | AUC | 0.764762 | 0.792698 | 0.757659 | 0.788230 | 0.793698 |
| original | steel-plates-fault | Log loss | 0.582998 | 0.501068 | 0.583495 | 0.503669 | 0.486960 |
| original | vehicle | Log loss | 0.552451 | 0.472309 | 0.552647 | 0.474000 | 0.452890 |
| original | quake | RMSE | 0.188565 | 0.188338 | 0.188640 | 0.188482 | 0.188153 |
| original | sensory | RMSE | 0.695145 | 0.688509 | 0.696244 | 0.689462 | 0.681678 |
| original | socmob | RMSE | 20.232109 | 18.599392 | 20.137184 | 18.668111 | 15.394658 |
| original | space_ga | RMSE | 0.122536 | 0.116453 | 0.122478 | 0.116683 | 0.108390 |
| original | wine_quality | RMSE | 0.682665 | 0.631040 | 0.681954 | 0.629432 | 0.610589 |
| original | colleges | RMSE | 0.154117 | 0.147766 | 0.154116 | 0.148130 | 0.142411 |
| original | abalone | RMSE | 2.186999 | 2.157840 | 2.191642 | 2.163830 | 2.144486 |
| original | house_prices_nominal | RMSE | 30338.240784 | 28036.774964 | 30371.135624 | 28215.639313 | 25741.216788 |
| original | blood-transfusion-service-center | AUC | 0.747592 | 0.740284 | 0.746097 | 0.738635 | 0.742175 |
| original | qsar-biodeg | AUC | 0.914943 | 0.929380 | 0.914985 | 0.925061 | 0.931791 |
| original | pc4 | AUC | 0.933387 | 0.948303 | 0.931776 | 0.941851 | 0.948372 |
| original | cmc | Log loss | 0.903595 | 0.897894 | 0.903519 | 0.899870 | 0.894685 |
| original | car | Log loss | 0.176130 | 0.080051 | 0.176047 | 0.079893 | 0.034770 |
| original | segment | Log loss | 0.218002 | 0.168360 | 0.217971 | 0.168466 | 0.167739 |
| original | kr-vs-kp | AUC | 0.996806 | 0.999306 | 0.996850 | 0.998998 | 0.999089 |
| original | first-order-theorem-proving | Log loss | 1.194524 | 1.058395 | 1.192685 | 1.060429 | 1.050396 |

### Paired effects

| Panel | Task ID | Task | Metric | Overall | Portfolio at Azure | Portfolio at cap | Selector at CFO | Selector at prefix 3 | Portfolio main | Selector main | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| later | 167210 | Moneyball | RMSE | +4.618% | +5.212% | +5.482% | -0.864% | -0.595% | +5.347% | -0.729% | +0.269% |
| later | 168350 | phoneme | AUC | +0.0288036 | +0.0288282 | +0.028088 | +0.000715589 | -2.45955e-05 | +0.0284581 | +0.000345497 | -0.000740185 |
| later | 233211 | diamonds | RMSE | +12.507% | +12.862% | +12.556% | -0.049% | -0.356% | +12.709% | -0.202% | -0.307% |
| later | 359936 | elevators | RMSE | +15.162% | +15.068% | +15.242% | -0.080% | +0.094% | +15.155% | +0.007% | +0.175% |
| later | 359954 | eucalyptus | Log loss | +4.082% | +6.584% | +4.090% | -0.008% | -2.503% | +5.337% | -1.255% | -2.495% |
| later | 359970 | GesturePhaseSegmentationProcessed | Log loss | +17.998% | +17.965% | +17.917% | +0.081% | +0.033% | +17.941% | +0.057% | -0.048% |
| later | 359971 | PhishingWebsites | AUC | +0.00643334 | +0.00651802 | +0.00631919 | +0.000114153 | -8.46763e-05 | +0.0064186 | +1.47385e-05 | -0.00019883 |
| later | 359981 | jungle_chess_2pcs_raw_endgame_complete | Log loss | +31.669% | +31.576% | +31.548% | +0.121% | +0.093% | +31.562% | +0.107% | -0.029% |
| later | 359982 | bank-marketing | AUC | +0.00756286 | +0.00789432 | +0.00826687 | -0.000704003 | -0.000331454 | +0.00808059 | -0.000517728 | +0.000372549 |
| original | 146818 | Australian | AUC | +0.00370353 | +0.00606027 | +0.00573254 | -0.00202901 | -0.00235674 | +0.00589641 | -0.00219287 | -0.000327732 |
| original | 168757 | credit-g | AUC | +0.0234683 | +0.0279365 | +0.0305714 | -0.00710317 | -0.00446825 | +0.029254 | -0.00578571 | +0.00263492 |
| original | 168784 | steel-plates-fault | Log loss | +13.607% | +14.053% | +13.692% | -0.085% | -0.446% | +13.873% | -0.266% | -0.361% |
| original | 190146 | vehicle | Log loss | +14.201% | +14.507% | +14.236% | -0.035% | -0.306% | +14.371% | -0.171% | -0.271% |
| original | 359930 | quake | RMSE | +0.044% | +0.120% | +0.084% | -0.040% | -0.076% | +0.102% | -0.058% | -0.037% |
| original | 359931 | sensory | RMSE | +0.818% | +0.955% | +0.976% | -0.158% | -0.137% | +0.965% | -0.148% | +0.021% |
| original | 359932 | socmob | RMSE | +7.730% | +8.070% | +7.261% | +0.469% | -0.340% | +7.666% | +0.065% | -0.809% |
| original | 359933 | space_ga | RMSE | +4.776% | +4.964% | +4.729% | +0.047% | -0.187% | +4.847% | -0.070% | -0.234% |
| original | 359935 | wine_quality | RMSE | +7.798% | +7.562% | +7.694% | +0.104% | +0.235% | +7.628% | +0.170% | +0.131% |
| original | 359942 | colleges | RMSE | +3.885% | +4.121% | +3.884% | +0.001% | -0.236% | +4.003% | -0.117% | -0.237% |
| original | 359944 | abalone | RMSE | +1.059% | +1.333% | +1.272% | -0.212% | -0.274% | +1.302% | -0.243% | -0.062% |
| original | 359951 | house_prices_nominal | RMSE | +6.996% | +7.586% | +7.105% | -0.108% | -0.590% | +7.345% | -0.349% | -0.481% |
| original | 359955 | blood-transfusion-service-center | AUC | -0.00895731 | -0.00730803 | -0.00746187 | -0.00149543 | -0.00164928 | -0.00738495 | -0.00157235 | -0.000153843 |
| original | 359956 | qsar-biodeg | AUC | +0.0101181 | +0.0144369 | +0.0100765 | +4.16708e-05 | -0.00431881 | +0.0122567 | -0.00213857 | -0.00436048 |
| original | 359958 | pc4 | AUC | +0.00846482 | +0.0149161 | +0.0100754 | -0.00161058 | -0.00645127 | +0.0124957 | -0.00403093 | -0.00484069 |
| original | 359959 | cmc | Log loss | +0.412% | +0.631% | +0.404% | +0.008% | -0.219% | +0.517% | -0.105% | -0.227% |
| original | 359960 | car | Log loss | +54.639% | +54.550% | +54.592% | +0.047% | +0.090% | +54.571% | +0.068% | +0.043% |
| original | 359963 | segment | Log loss | +22.723% | +22.772% | +22.709% | +0.014% | -0.049% | +22.740% | -0.017% | -0.063% |
| original | 359965 | kr-vs-kp | AUC | +0.00219225 | +0.00249964 | +0.00214845 | +4.38079e-05 | -0.000307388 | +0.00232404 | -0.00013179 | -0.000351196 |
| original | 359969 | first-order-theorem-proving | Log loss | +11.226% | +11.396% | +11.072% | +0.154% | -0.170% | +11.234% | -0.008% | -0.324% |

