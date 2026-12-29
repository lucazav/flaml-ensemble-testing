# Ensemble methods in FLAML 3.1.0 and Azure Machine Learning AutoML

**FLAML offers optional stacking. Azure AutoML evaluates weighted voting and stacking as separate candidates.** The two systems also select different inputs for stacking. FLAML ranks individual learners by validation loss. Azure tests how much each pipeline contributes to a combined prediction, so multiple configurations of one algorithm can earn a place in the ensemble.

This comparison covers the post-search combination of tabular classification and regression pipelines. Algorithms such as Random Forest and LightGBM can themselves be base learners in either system. The FLAML findings come from the [v3.1.0 source](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3837-L3950) and 12 local runs. The Azure findings come from the v2 SDK, public Microsoft Python packages, and two generated scripts. No managed Azure jobs were run. Internal limits and defaults below apply to the package versions listed at the end.

| Stage | FLAML AutoML 3.1.0 | Azure AutoML for tabular data |
|---|---|---|
| Activation | `ensemble=False` by default. Use `True` or a nonempty dictionary for stacking. | Both methods normally enabled given enough trials. The v2 SDK exposes `enable_vote_ensemble` and `enable_stack_ensemble`. |
| Candidates | Best valid configuration per learner name. | Up to 50 valid trial pipelines ranked by the primary metric. |
| Selection | Top two, followed by any remaining learners with loss strictly below four times the best loss. | Caruana ensemble selection with sorted initialization, repeated selection and retention of the best combination seen. |
| Weighted voting | Unavailable through `ensemble`. | Weighted mean of class probabilities or numeric predictions. |
| Stacking inputs | Predictions plus preprocessed input features by default. | Predictions from the distinct selected pipelines. |
| Validation for stacking | Scikit-learn generates fresh out-of-fold predictions using five folds by default. | Reuses validation predictions or out-of-fold predictions from the job. |
| Final model | A successful stack becomes `automl.model`. Search metrics still describe the best single learner. | Ensemble trials get their own scores. A single model can still win the job. |

## How FLAML builds the stack

1. [Selection](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3838-L3869) sorts learner states with a valid `best_config` by increasing `best_loss`. For losses of 0.10, 0.15, 0.39 and 0.40, only the first three enter the stack. The strict threshold applies from the third learner onward. If the best loss is zero and all losses are nonnegative, only the first two qualify. FLAML skips stacking if fewer than two learners qualify.
2. [Stack construction](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3869-L3944) recreates each base learner with its selected hyperparameters. `StackingClassifier` or `StackingRegressor` fits base learners on all available training rows for inference. To train the final estimator, it generates out-of-fold predictions. Each row gets a prediction from a copy of the base learner fitted without that row. The earlier hyperparameter search may already have used the row.
3. [Scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/ensemble/_stacking.py#L200-L277) resolves `cv=None` to five folds here. Setting `n_splits=3` in FLAML changes the search folds. FLAML does not forward the search splitter or fold count to the stacker. See [FLAML issue #709](https://github.com/microsoft/FLAML/issues/709).
4. `passthrough=True` adds the input columns to the predictions. If fitting raises a `ValueError` with passthrough enabled, FLAML retries without it. The ensemble dictionary also accepts `n_jobs` and `final_estimator`. An explicit final estimator may run its own internal cross-validation, but FLAML does not tune its hyperparameters.

### Why the final estimator can change

The [docstring](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L331-L340) says the best model found during search becomes the final estimator when none is specified. The [implementation](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3890-L3906) passes the current value of `self._trained_estimator`. During [sequential search](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3669-L3679), this attribute can remain `None` when [`retrain_final` is active](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L2909-L2921). Scikit-learn then falls back to [`LogisticRegression`](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/ensemble/_stacking.py#L623-L628) for classification and [`RidgeCV`](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/ensemble/_stacking.py#L995-L1000) for regression. When FLAML supplies the search winner, scikit-learn clones its configuration and fits it on the second-level inputs.

Inspect `automl.model.final_estimator` to see what the stacker received and `automl.model.final_estimator_` to see what it fitted. Check that the model is a stacker first. `automl.best_estimator` and [`automl.best_loss`](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L880-L888) describe the individual search winner. The stack construction branch replaces the model without comparing its score against that winner.

## How Azure selects and weights pipelines

[Microsoft describes the ensemble algorithm](https://learn.microsoft.com/en-us/azure/machine-learning/concept-automated-ml?view=azureml-api-2#ensemble) at a high level. The public `azureml-automl-runtime` package provides the implementation details.

1. `EnsembleBase` excludes other ensembles and trials with missing scores. It sorts eligible trials by the primary metric and fetches up to 50 pipelines.
2. `EnsembleSelector.select()` starts with up to five pipelines within 5% of the best individual score, subject to the iteration budget. This relative threshold applies only to initialization.
3. At each step the selector tests every possible addition, including pipelines already in the ensemble. It adds the one yielding the best score and separately tracks the best combination visited. In the inspected core package, the default selection budget is `min(15, iterations)`. The best combination can be shorter.
4. For voting, a pipeline selected n times in the best combination of N entries receives weight n/N. Classification averages the probabilities for each class before picking a label. Regression averages numeric predictions.

### Two examples from generated Azure code

The [classification script generated by SDK 1.60.0](https://github.com/gargi510/driver-churn-prediction-azureml-pipeline/blob/2dad163a5bca098263410d06aa20c1674d29128a/script.py#L296-L525) constructs a `PreFittedSoftVotingClassifier`. The table expresses its weights as equivalent fractions.

| Pipeline | Algorithm | Weight |
|---|---|---:|
| 0 | XGBoost | 6/15 |
| 1 | LightGBM, 100 configured trees | 5/15 |
| 2 | Random Forest | 2/15 |
| 3 | Extra Trees | 1/15 |
| 4 | LightGBM, 25 configured trees | 1/15 |

The [regression script generated by SDK 1.54.0](https://github.com/murilovpinheiro/azure-automl-tutorial/blob/0bda86b64a0f935e55ff7ff14f35475cf1154459/script.py#L260-L355) constructs a `PreFittedSoftVotingRegressor` with XGBoost and LightGBM, each weighted 0.5. Both scripts record the final composition. The runtime selector explains how the weights were obtained.

## How Azure trains the stack

The stack takes the **distinct pipelines** selected by the same algorithm. Selection frequencies determine voting weights. A separate second-level estimator learns how to combine the selected predictions for stacking.

- **Cross-validation.** The runtime combines out-of-fold predictions to fit the final meta-learner. For each scoring fold it excludes the corresponding rows when fitting the scoring meta-learner.
- **Holdout.** The inference meta-learner trains on base predictions for the validation set. To score on that validation set, the runtime trains a separate scoring meta-learner using an internal training split, typically 80/20. The 20% setting applies to this scoring step.
- **Classification.** The runtime selects `LogisticRegressionCV` when class counts allow it and `LogisticRegression` otherwise. The CV variant can use the primary metric. The runtime can also balance classes depending on that metric.
- **Regression.** For tabular tasks with enough observations the runtime uses `ElasticNetCV`, falling back to `ElasticNet` for smaller samples. The [v2 SDK](https://github.com/Azure/azure-sdk-for-python/blob/1ae92a5b3d5fb18f07a8452570d417f287cd0092/sdk/ml/azure-ai-ml/azure/ai/ml/entities/_job/automl/stack_ensemble_settings.py#L12-L48) also supports alternatives such as LightGBM.

### Why disabling passthrough can still leave different inputs

With three pipelines and three classes, [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/ensemble/_stacking.py#L105-L139) keeps all three probability columns per pipeline. Azure drops the first probability column of each pipeline because the probabilities sum to one. With ten input features, FLAML produces **19 columns** with passthrough and **9** without it. The same three pipelines would produce **6** columns in Azure. For binary classification both systems keep one probability per pipeline, and FLAML can append the input features.

## Designing a fair comparison

To approximate Azure's second-level architecture, pass one of these dictionaries as `ensemble` to `AutoML.fit`.

```python
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV

classification = {"passthrough": False, "final_estimator": LogisticRegressionCV(scoring="accuracy")}
regression = {"passthrough": False, "final_estimator": ElasticNetCV()}
```

Base selection, fold assignment, multiclass encoding and internal scoring can still differ. The example uses accuracy for the classifier. To reproduce Azure voting, select pipelines and estimate weights from validation predictions. Uniform weights would impose a different rule.

Reserve a shared external test set before running either search. Compare the best individual models, the FLAML stack, Azure voting and the Azure stack on that set under a common metric and budget. To isolate the combination rule, use identical out-of-fold predictions from the same base learners. Measure search, final fitting and inference costs separately.

**Forecasting.** The FLAML branch examined here accepts only `binary`, `multiclass` and `regression`. Azure's [forecasting job](https://github.com/Azure/azure-sdk-for-python/blob/1ae92a5b3d5fb18f07a8452570d417f287cd0092/sdk/ml/azure-ai-ml/azure/ai/ml/entities/_job/automl/tabular/forecasting_job.py#L494-L506) disables stacking by default and supports voting. Requesting ONNX compatibility also [disables stacking](https://github.com/Azure/azure-sdk-for-python/blob/1ae92a5b3d5fb18f07a8452570d417f287cd0092/sdk/ml/azure-ai-ml/azure/ai/ml/entities/_job/automl/tabular/automl_tabular.py#L372-L385) in the v2 SDK.

## Reproducing the FLAML checks

Run [`python verify_stacking.py`](verify_stacking.py) with FLAML 3.1.0 and its AutoML dependencies. The checks used Python 3.12.14, scikit-learn 1.10.0, LightGBM 4.7.0 and NumPy 2.6.0. The installed `automl.py` matched Git blob `f3e6c31b7267388135148de877d633d6a1b10bc6` from the release tag. Each task used 400 synthetic rows, 10 features and three learners in round-robin order. These checks cover model structure. They do not measure predictive superiority.

| Local configuration | Binary and three-class classification | Regression |
|---|---|---|
| Internal holdout, `retrain_full=True` | LogisticRegression | RidgeCV |
| Internal holdout, `retrain_full=False` | RandomForestEstimator, the search winner | RandomForestEstimator, the search winner |
| Three-fold search, `retrain_full=True` | LogisticRegression | RidgeCV |
| Explicit estimator, `passthrough=False` | LogisticRegressionCV | ElasticNetCV |

## Microsoft package references

Line numbers refer to the Python files in the linked PyPI wheels.

| Package | Files and lines |
|---|---|
| [azureml-automl-runtime 1.62.0.post1](https://pypi.org/project/azureml-automl-runtime/1.62.0.post1/#files) | Under `azureml/automl/runtime/`, see `ensemble_base.py` 34–145, 180–213 and 315–417 for candidates and metrics. See `_ml_engine/ensemble/ensemble_selector.py` 27–33, 122–244 and 438–447 for selection and weights. See `voting_ensemble_base.py` 39–103 and `stack_ensemble_base.py` 96–245, 246–378 and 379–490 for the two methods. |
| [azureml-training-tabular 1.62.0.post1](https://pypi.org/project/azureml-training-tabular/1.62.0.post1/#files) | Under `azureml/training/tabular/models/`, see `stack_ensemble.py` 232–249 for dropping the first column and `voting_ensemble.py` 23–121 and 129–210 for voting models. |
| [azureml-automl-core 1.62.0.post3](https://pypi.org/project/azureml-automl-core/1.62.0.post3/#files) | See `azureml/automl/core/automl_base_settings.py` 57–58, 110–112 and 596–647 for limits and defaults. See `azureml/automl/core/shared/constants.py` 303 for the training fraction. |
| [azure-ai-ml 1.36.0](https://pypi.org/project/azure-ai-ml/1.36.0/) | [Tabular job settings in Microsoft's SDK](https://github.com/Azure/azure-sdk-for-python/blob/1ae92a5b3d5fb18f07a8452570d417f287cd0092/sdk/ml/azure-ai-ml/azure/ai/ml/entities/_job/automl/tabular/automl_tabular.py#L345-L390). These client options are distinct from the runtime's implementation details. |
