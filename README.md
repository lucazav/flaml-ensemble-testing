# FLAML ensemble testing

[Read the comparison of FLAML 3.1.0 and Azure AutoML](comparison.md) for the selection rules, voting weights, stacking inputs and source references.

Run the 12 local checks with Python 3.12 in a virtual environment.

```sh
python -m pip install "flaml[automl]==3.1.0" "scikit-learn==1.10.0" "lightgbm==4.7.0" "numpy==2.6.0"
python verify_stacking.py
```

[The script](verify_stacking.py) uses synthetic data and requires no Azure credentials. Compare `winner`, `supplied` and `fitted` in the output to see how the search winner, the estimator passed to scikit-learn and the fitted meta-learner can differ.
