# When does combining models improve FLAML predictions?

[Choosing a setting](#what-should-i-configure) · [A worked example](#a-real-example-of-the-result-that-prompted-this-project) · [How Azure inspired the vote](#why-azure-machine-learning-led-me-to-caruana-selection) · [Results on 60 datasets](#what-happened-on-60-new-datasets) · [Choosing a portfolio](#which-configurations-should-flaml-try-first) · [New classification results](#did-the-multiclass-result-hold-up-on-new-datasets) · [Validation on 50 fresh datasets](#did-adaptive-validation-help-on-50-new-datasets) · [Running the examples](#run-the-examples-locally)

## Why I started this project

I used FLAML in my own work after suggesting a fix for a problem with its ensembles. FLAML is a tool that tries different ways to make predictions from historical data. It found a good individual model. I asked it to combine several models into an **ensemble**, expecting their combined predictions to be more accurate. When I evaluated the final predictions, **the ensemble performed worse than the best model FLAML had found**.

That left me with two questions. Had I missed a setting that would tell FLAML to keep the better result? And could the approach used by Azure Machine Learning help me get more value from the models FLAML had already tried?

The earlier [problem I reported in FLAML 2.5.0](https://github.com/microsoft/FLAML/issues/1511) concerned regression, where the model predicts a number. A change in scikit-learn made it misidentify a regression model, so FLAML could fail while building the ensemble. The [compatibility fix](https://github.com/microsoft/FLAML/pull/1512) addressed that failure. A maintainer [pointed me to version 2.6.0](https://github.com/microsoft/FLAML/issues/1511#issuecomment-4331843045). Once the ensemble could be built, there was still a separate question about its predictive quality.

**FLAML can produce a weaker ensemble even when the settings are correct.** In FLAML 3.1.0, enabling the built-in ensemble asks FLAML to build a combination called a *stack*. If it succeeds, FLAML uses that stack for prediction. It does not first require the stack to beat the best individual model. To establish exactly what happened in my original comparison, we would need the settings, data splits and predictions from that run. The [reproducible example below](#a-real-example-of-the-result-that-prompted-this-project) shows how it can happen.

I built this project to try a second approach. Azure Machine Learning's automated machine learning service can give several models different weights according to how well their predictions work together. This repository brings that idea to a local FLAML search. It lets you inspect the weights, compare the combined prediction with the individual winner and decide which one to use. You can run it without an Azure account.

## What should I configure?

Suppose a team wants to predict the number of days it will take to settle an insurance claim. They already have a model that gives reasonable estimates. They are willing to run several models for every claim if doing so reduces the error enough to justify the extra work.

There are three different decisions in this example. Which individual model is best? How should the predictions be combined? Is the improvement large enough to use the combination in production?

The table distinguishes two tools. `AutoML` is part of FLAML. `CaruanaAutoML` is the extension provided by this project. In both, `fit` means training on historical records. A **validation score** measures how well a candidate predicts known outcomes on records set aside for comparison.

| What you want to do | Setting | What happens when you ask for a prediction |
| --- | --- | --- |
| Use standard FLAML to find one model | `AutoML.fit(..., ensemble=False)` | This is the native default. FLAML returns the winner of its search. |
| Ask standard FLAML to combine models | `AutoML.fit(..., ensemble=True)` | If at least two suitable learners are available, FLAML tries to build a stack. A successfully fitted stack supplies the predictions. |
| Use a weighted average inspired by Azure AutoML | `CaruanaAutoML(strategy="vote")` | This is the default in this project's extension. It uses the selected combination, even if its internal score is worse than the individual winner's score. |
| Use the weighted average only when it improves the internal validation score | `CaruanaAutoML(strategy="auto")` | The extension compares the two scores from one search. It keeps the individual winner on a loss or a numerical tie. |
| Inspect the individual winner from that same search | `CaruanaAutoML(strategy="single")` | The extension returns the individual model's predictions. You can also request these after fitting either of the other strategies. |

**For the original requirement, use `strategy="auto"` if the decision should depend on FLAML's internal validation results.** For native FLAML stacking, make the decision yourself on a separate comparison sample. If the business requires a minimum improvement, apply that threshold on the comparison sample for either method. The extension's automatic rule accepts even a very small improvement.

No setting can guarantee that an ensemble will outperform the best individual model on future cases. We can control the evidence required to choose it and then measure how well that decision holds up.

If training time is limited, you can also choose **which configurations FLAML tries first**. Start with `CaruanaAutoML()` for standard FLAML search and a weighted vote. Compare it with `CaruanaAutoML(portfolio="cost-three")` or `CaruanaAutoML(portfolio="cost-six")` to see whether a [prepared list of starting configurations](#which-configurations-should-flaml-try-first) helps. You can use any of the three prediction strategies with each starting option.

## What FLAML means by the best model

FLAML is a Python library for automated machine learning, often shortened to AutoML. You give it historical records, the outcome you want to predict and a way to measure success. FLAML tries different learning algorithms and settings. One training attempt with a particular set of settings is a **trial**.

For the claims example, a trial might train a random forest with 50 decision trees. A second trial could use the same algorithm with 100 trees. A third might try LightGBM, an algorithm that builds trees in sequence to correct earlier errors. Settings such as the number of trees are called **hyperparameters**. Changing them can change the predictions, even when the algorithm and training records stay the same.

FLAML scores the trials on **validation data**. These are records with known outcomes that it uses to compare candidates. The best individual model is the one that did best according to the chosen scoring rule during the search. Here, *individual* means one trained configuration. A random forest counts as one configuration even though it contains many trees.

### How native stacking works

If you enable stacking, FLAML 3.1.0 takes the best configuration it found for each eligible learner. It starts with the two best learners and can include others whose validation loss is less than four times the winner's loss. A loss is a measure of error, so lower is better. If fewer than two learners qualify, there is no stack to build.

The selected models now make predictions for the same claims. A second model learns how to use those estimates to predict the actual settlement time. This second model is called the **final estimator**. It might learn that one estimate is more reliable on simple claims and another works better on complex ones.

To teach the final estimator, scikit-learn divides the training records into groups called *folds*. For each group it fits copies of the individual models on the other groups and asks them to predict the group left out. This gives the final estimator examples of how the individual models behave on records withheld from their fitting step. By default it also receives the original input columns after FLAML has prepared them. The finished stack uses individual models fitted again on the available training records.

A stack can improve results when its members make different mistakes. If they all underestimate complex claims, combining their estimates may preserve that error. The final estimator can also learn relationships that happened to hold in the training sample and disappear on later claims. Both outcomes are possible with a successful fit.

### Why the score in the search log can be misleading

Three pieces of output answer different questions.

| FLAML output | What it tells you |
| --- | --- |
| `automl.best_estimator` and `automl.best_config` | Which learner and settings won the individual search. |
| `automl.best_loss` | The validation loss of that individual winner. It remains the winner's search result after stacking. |
| `automl.model` and `automl.predict(...)` | The model FLAML actually uses and the predictions it makes. With successful stacking, this is the stack. |

For example, the search log might show a root mean squared error of 4.2 days. If you then score the stack on a later month and obtain 4.7 days, the difference could come from the model, the month, or both. To measure what stacking changed, get predictions from the single model **and** the stack for the same claims in that month. Score both against the same actual settlement dates using the same calculation.

Check the units too. For a ranking measure called ROC AUC, a score of 0.90 can appear in the FLAML search as a loss of 0.10 because FLAML minimizes one minus the score. Comparing those two numbers directly would make the results look very different even when they describe identical performance.

### Did this change in newer versions?

I checked the default setting and the code that assigns the final model in the following versions. In each one, stacking is off by default. When stacking is enabled and succeeds, the code assigns the stack without a final comparison against the individual winner.

| FLAML source inspected | Why it matters |
| --- | --- |
| [2.5.0](https://github.com/microsoft/FLAML/blob/v2.5.0/flaml/automl/automl.py#L3222-L3332) and [2.6.0](https://github.com/microsoft/FLAML/blob/v2.6.0/flaml/automl/automl.py#L3222-L3332) | These cover the original compatibility report and the release recommended by the maintainer. |
| [2.8.0](https://github.com/microsoft/FLAML/blob/v2.8.0/flaml/automl/automl.py#L3337-L3445) | The same decision appears in this later 2.x release. |
| [3.1.0](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3838-L3950) | This was the [latest GitHub release](https://github.com/microsoft/FLAML/releases/tag/v3.1.0) at the time of this check. It is the version used for the experiments and the runnable examples here. |
| [Development snapshot 91a79fa](https://github.com/microsoft/FLAML/blob/91a79fa3a4243fabb9e7fbe84796298b5c677887/flaml/automl/automl.py#L4110-L4234) | This checks changes made after the release. A later revision may behave differently. |

There is a second setting worth checking. **Retraining** means fitting a chosen configuration again using all available training rows. In our local FLAML 3.1.0 tests, changing `retrain_full` could also change the final estimator used by the stack.

With an internal validation split and the default `retrain_full=True`, FLAML passed no explicit final estimator in the cases we tested. Scikit-learn chose logistic regression for classification and `RidgeCV` for regression. Both are ways to learn a combination from the inputs. With `retrain_full=False`, the stack received the winning learner's configuration instead. It fitted a new copy to combine the inputs. This gives no assurance that it will match or improve the original winner's score.

If the choice of final estimator matters, specify it explicitly. After fitting, inspect `automl.model.final_estimator_` on a fitted stack to see what actually ran. The [12 structural checks](verify_stacking.py), [implementation notes](comparison.md#why-the-final-estimator-can-change) and [FLAML issue #1786](https://github.com/microsoft/FLAML/issues/1786) document this behavior.

### What changes in stacking with standardized logistic regression?

In our classification benchmarks, the native stack and the standardized stack both use logistic regression to turn the base learners' predictions into class probabilities. The native stack leaves the choice of final estimator to FLAML. The internal holdout and full-refit settings in these runs led to scikit-learn's default logistic regression, with a limit of 100 solver iterations. See the preceding explanation of why FLAML can choose a different final estimator with other fit settings.

You can configure the standardized stack directly in FLAML 3.1.0. The standardized stack supplies `make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))` as `ensemble["final_estimator"]`. The scaler centers and rescales every numerical column that reaches the final estimator. For example, a probability between 0 and 1 can sit next to a spending amount in thousands of dollars when `passthrough=True`. Standardizing those columns gives the solver inputs with comparable variation. If FLAML fits the stack using predictions alone, only those columns get scaled. The scaler learns its statistics during fitting and uses the same values at prediction time. The base learners are trained as usual.

The limit of 2,000 gives the solver more room to fit the final logistic regression. These solver iterations are separate from the 15 AutoML trials used to search for base model configurations. Since we changed both the scaling and the iteration limit, the benchmark measures their combined effect. The independent classification report shows why convergence and held-out predictive quality should be checked separately. [Stacking results on the new datasets](results/confirm/REPORT.md#what-happened-to-the-two-stacks)

## A real example of the result that prompted this project

The [native stacking example](examples/compare_stacking.py) uses two datasets included with scikit-learn. One asks whether a case belongs to one of two classes. The other predicts a numerical measure of diabetes progression. They are small educational examples that anyone can rerun locally.

For each dataset, the script sets aside one tenth of the rows as a final test. From the remaining rows it reserves a separate sample to decide whether to use the stack. FLAML receives only the rows left for training and runs 15 trials. It performs its own internal validation during this search.

The script finds the component of the fitted stack that corresponds to FLAML's winning learner. That component has been trained again on the same training rows as the other members. This makes it possible to compare the original winning configuration with the stack **from a single search**. Running a second AutoML search could have produced a different winner.

The table shows two rounds from the diabetes example. The score is **root mean squared error (RMSE)**. It measures the size of prediction errors in the same units as the outcome, with a larger penalty for large mistakes. Lower is better.

| Round | Single on comparison rows | Stack on comparison rows | Choice made before testing | Single on test rows | Stack on test rows |
| --- | ---: | ---: | --- | ---: | ---: |
| 1 | 60.27 | 53.70 | Stack | 54.35 | **49.88** |
| 10 | 60.74 | 55.42 | Stack | **58.02** | 58.38 |

In round 10 the comparison sample gave a good reason to choose the stack. On the final test rows the single model had a slightly smaller error. The difference was less than 1%, so a team might consider it too small to matter. The example shows why choosing a model and estimating how well it will perform are separate steps.

We repeated the comparison ten times, rotating the group reserved for testing. The stack achieved a better raw score in nine rounds and a worse score in one round on **each** dataset. The training groups overlap, so the rounds do not represent ten separate business problems. The larger study later in this document counts each dataset once.

## Why Azure Machine Learning led me to Caruana selection

[Azure Machine Learning AutoML](https://learn.microsoft.com/en-us/azure/machine-learning/concept-automated-ml?view=azureml-api-2#ensemble) offers both stacking and weighted voting for tabular data. An eligible ensemble gets its own evaluation, so an individual model can still finish first. I wanted to explore how Azure chooses the members of a vote and whether the same idea could work with FLAML's trial predictions.

A useful clue comes from a [Python script generated by Azure AutoML](https://github.com/gargi510/driver-churn-prediction-azureml-pipeline/blob/2dad163a5bca098263410d06aa20c1674d29128a/script.py#L296-L525). It contains two LightGBM models. One has 100 trees and a weight of 5/15. The other has 25 trees and a weight of 1/15. The remaining weight goes to three other models. Both versions of LightGBM contributed something useful to that combination.

The method is called **Caruana ensemble selection**. Its central question is simple. Given the predictions we already have, which candidate would improve the combined prediction the most if we added it now?

### How the weights are learned

Imagine that three models estimate how long a claim will take. The table shows what they predict for one new claim. Their weights have already been learned from historical claims with known settlement dates.

| Model | Predicted days | Times selected | Share of the vote | Contribution |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 10 | 3 | 50% | 5 days |
| LightGBM with one set of settings | 16 | 2 | 33⅓% | 5⅓ days |
| LightGBM with another set of settings | 22 | 1 | 16⅔% | 3⅔ days |
| **Combined prediction** | | **6** | **100%** | **14 days** |

The two LightGBM configurations have different settings, so they can make different predictions. The random forest was selected three times. It runs once for this claim, and its prediction receives half the total weight. For a classification problem, such as whether a claim will be late, the same calculation averages the probabilities for each outcome.

Here is how this project learns the weights.

1. **Collect comparable predictions.** During the FLAML search, save predictions for records left out of each trial's training step. Keep up to 50 valid candidates, ranked by the chosen metric. Several trials from the same algorithm can qualify.
2. **Form a starting group.** Begin with up to five of the strongest candidates whose individual scores are within 5% of the best. The selection budget can reduce the size of this group. This 5% rule only affects the starting group.
3. **Try one addition at a time.** Temporarily add each candidate to the current group, average the predictions and measure the result against the known outcomes. Keep the addition that gives the best combined score at this step. A candidate can be selected again. This is how a model earns more weight.
4. **Remember the best group seen.** A later addition can make the score worse. The selector keeps the earliest group with the best score it encountered. By default it uses up to 15 selections, including the starting group, limited by the configured number of search trials.
5. **Prepare the chosen models for new cases.** Divide each candidate's selection count by the size of the retained group to obtain its weight. Fit each distinct selected configuration once on all training rows, reusing the fitted winner where possible.

A group can start with several models. Its best score along the way may still fall short of the best individual score. This is why the extension offers a separate `"auto"` decision after it has learned the weights.

### How closely does this follow Azure?

We compared the selector with the relevant methods from Microsoft's public `azureml-automl-runtime` package, version `1.62.0.post1`. We gave both implementations the same predictions, ranking and scoring calculation. Across **58 constructed examples and 20 examples from real datasets**, they agreed on the selection order, the point at which the best group was reached, the weights and the score.

That check isolates the selection algorithm. FLAML trains the models here. This project handles the final refits and the optional choice between the vote and the single model. We did not run a managed Azure job or compare the overall accuracy of Azure and FLAML. The [technical comparison](comparison.md), [recorded checks](results/azure-parity.json) and [instructions for repeating them](docs/reproduction.md#check-selector-parity-with-microsofts-runtime) explain the scope.

## What happened on 60 new datasets?

We froze the model code and [evaluation plan](benchmarks/INDEPENDENT_PROTOCOL.md) before testing on a new collection of 60 datasets. We checked the sources against the datasets used in earlier experiments. There were 20 problems of each kind.

| Type of question | Example | Measure of success |
| --- | --- | --- |
| Binary classification | Will a claim be late? | **ROC AUC** measures how well the model ranks positive cases above negative ones. Higher is better. A value of 0.5 corresponds to random ranking. |
| Multiclass classification | Which of several categories does this claim belong to? | **Log loss** rewards assigning more probability to the correct category. It penalizes confident mistakes heavily. Lower is better. |
| Regression | How many days will settlement take? | **RMSE** measures prediction error in the original units. Lower is better. |

We rotated ten test groups per dataset and used three different random starting values, called *seeds*, to see how much the search varied. We averaged the results within each dataset. A large dataset and a small dataset each contributed one result.

The main comparison gave each method the same target training time for a given dataset. It included searching, combining models and fitting them again. We used a short preliminary run to estimate a suitable allowance for each dataset. The primary budget, called **2×** in the detailed tables, was twice that allowance. The three methods below met our time tolerances across all 60 datasets. Each used about 888 seconds in total across its 1,800 fits.

| First method compared with second method | First method better | Practical tie | First method worse |
| --- | ---: | ---: | ---: |
| Caruana weighted vote vs FLAML single | **36** | 17 | 7 |
| Native FLAML stacking vs FLAML single | 34 | 7 | 19 |
| Caruana weighted vote vs native FLAML stacking | 27 | 13 | 20 |

A result counted as better only when ROC AUC increased by more than 0.001 or the error measure fell by more than 1% relative to the second method. Smaller differences counted as practical ties. For example, an RMSE reduction from 10 days to 9.95 days would count as a tie.

**The strongest evidence supports offering the weighted vote as an option alongside the single model.** Its advantage over the single model passed the statistical checks we set in advance, including a correction for testing several comparisons. The evidence was insufficient to conclude that voting consistently beats stacking. A result of 36 wins out of 60 describes these datasets. It is not a forecast of the probability of success on your next project.

These numbers answer a different question from the earlier example. Here, each method had an independent search and could spend its time differently. The weighted vote used FLAML's usual initial configurations and always returned the vote.

We also tested what happened when the extension chose between the vote and its own single winner using internal validation. Compared with always using the vote, this automatic rule produced 51 practical ties, nine losses and no practical wins at the primary budget. Sometimes it rejected a vote that would have performed better on new records.

There are two important limits to the result.

- **Dataset size.** The datasets ranged from 120 to 28,155 rows. On the 12 datasets with at least 2,000 rows, voting recorded two wins, eight ties and two losses against the single model. This smaller comparison is exploratory. We need more evidence on larger problems.
- **Cost per prediction.** On the test machine, the median time to predict one row was about 3.05 milliseconds for the single model, 5.03 for stacking and 7.79 for the vote. A team scoring millions of records may value that difference more than a small gain in accuracy.

The study also tested equal numbers of trials. At 15, 30 and 60 trials the vote beat the independent single on 40, 45 and 46 datasets respectively. The vote took more training time in each comparison. Equal trial counts and equal training time answer different budgeting questions.

See the [independent report](results/independent/REPORT.md), [dataset inventory](results/independent/SOURCES.md) and [per-dataset scores](results/independent/tasks.csv). In the [offline comparison tool](results/independent/explore.html), choose A for the single model, B for native stacking and C for Caruana voting with FLAML's usual starting configurations.

A [follow-up study](results/specialists/REPORT.md) gave native stacking and voting the same three or six starting configurations and also compared both with their ordinary starts. It reused the 60 datasets to develop changes to the vote, then tested the choices on nine new datasets with 10,000 to 30,000 rows. Three-fold validation often helped when the number of trials was fixed. When training time was fixed, the original vote could evaluate more configurations and remained competitive. The new tests did not establish that the combined method was superior to stacking. You can [compare each method and dataset offline](results/specialists/explore.html). The variants evaluated in that study remain in the benchmark code.

## Which configurations should FLAML try first?

Imagine the claims team can afford to train 15 candidate models before tomorrow's forecast. It could let FLAML choose all 15 configurations. It could also use the first few trials to try settings that worked well at a modest training cost on earlier problems. The choice matters most when there is little time for the search to recover from an unhelpful start.

**A portfolio is an ordered list of settings to try at the beginning of one search.** Each entry names an algorithm and sets values such as how many trees to train and how many leaves each tree can have. Leaves are the groups of records for which a tree gives the same prediction. Allowing more leaves can help the model capture finer differences between groups. Each trial learns from your own training records. The package supplies the settings, so you need no previously trained models or benchmark downloads.

FLAML uses **Cost-Frugal Optimization (CFO)** by default in this local search. CFO starts with inexpensive settings and uses the results of earlier trials to decide which settings to try next. With a portfolio, CFO evaluates the supplied settings first. It then uses what it learned from those trials to choose further configurations. It keeps the same search history throughout.

| What to choose | First trials | How a limit of 15 trials is spent | When to try it |
| --- | --- | --- | --- |
| `portfolio=None` (default) | FLAML chooses its usual starting settings. | All 15 follow standard CFO. | Establish a baseline on a new problem. Keep it when the search has ample time, or when you need a different set of algorithms. |
| `portfolio="cost-three"` | One configuration each for random forest, Extra Trees and LightGBM, in that order. | 3 prepared trials and up to 12 further CFO trials. | Try it when training time is short and you want to leave more trials for adjustments based on your data. It is a useful first comparison for classification. |
| `portfolio="cost-six"` | The same three trials, followed by a second configuration for each algorithm in the same order. | 6 prepared trials and up to 9 further CFO trials. | Try it when you can afford a second round of settings early in the search. It is particularly worth comparing for short regression searches. |

For example, on a regression problem, the first random forest uses four trees, up to eight leaves per tree and 60% of the available features at each split. The second random forest also uses four trees, but allows up to 32 leaves and considers all features at each split. This gives the search two ways to model the same relationships. You can see the exact values for all three algorithms in the [starting configurations](flaml_ensemble/_starts.py).

We prepared separate lists for binary classification, multiclass classification and regression. The extension selects the appropriate list from the task and, for classification, the number of different outcomes in the training data. We used [15 development datasets](benchmarks/portfolio/SOURCES.md), five of each kind, to look for combinations that included a strong individual candidate while keeping the total time for the initial trials low. We kept the first three settings fixed when choosing the second round. The word *cost* refers to the training time used in that selection process. It gives no guarantee about the total training time on your data.

**Six starts do not mean six models in the final vote.** The original Caruana procedure considers the strongest valid trials from the entire search. A prepared configuration can receive no weight at all, while two different random forests can both receive a weight. The `portfolio` option controls the start of training. The `strategy` option controls whether predictions come from the vote, the individual winner or the internal comparison between them.

### What the portfolio comparisons showed

We compared each portfolio with standard CFO on the same independent panel described above. All three used `strategy="vote"`. Each cell lists the number of datasets where the portfolio was **better / practically tied / worse** than the standard start, using the same thresholds as above. For example, 32 / 13 / 13 means the three starts improved the result on 32 datasets, made little difference on 13 and made it worse on 13.

| Budget for each search | Three starts vs standard CFO | Six starts vs standard CFO |
| --- | ---: | ---: |
| Short training time (1×) | 32 / 13 / 13 | 31 / 15 / 10 |
| Primary training time (2×) | 23 / 20 / 17 | 30 / 17 / 13 |
| Longer training time (8×) | 13 / 32 / 15 | 17 / 28 / 15 |
| Exactly 15 trials, with no time limit | 35 / 11 / 14 | 35 / 14 / 11 |

The time comparisons include datasets where the two procedures used total training times within 5% of each other. At 1× this left 58 datasets for three starts and 56 for six. The other rows include all 60. To compare the two portfolios directly at 1×, use the 55 datasets where their times matched. Six starts beat three on 19, tied on 26 and lost on 10. On the 20 regression datasets the corresponding counts were 7, 12 and 1.

These results suggest which option to **test first**. The planned statistical comparisons did not establish a general advantage for either portfolio. With more time, many more results fell within the practical tie range. At 15 trials, the three-start searches used about 34% more total training time than standard CFO, and the six-start searches used about 40% more. If the deadline matters, measure the time until the complete predictor is ready.

The [paired results](results/independent/pairs.csv) use C for standard CFO, E for three starts and F for six. The study also limited the search to 4–128 trees per model and managed time across repeated runs, including final training. Selecting a portfolio in the library changes only the starting configurations. The [example below](#compare-the-three-starting-options) shows how to compare them under an equal trial limit.

## How to decide which prediction to use

Before running AutoML, agree on the business measure and the smallest improvement worth paying for. For example, a claims team could require a 2% reduction in RMSE and a response time below 20 milliseconds per claim. Those are illustrative requirements. The right limits depend on the cost of errors and the service that will use the prediction.

1. **Set aside the final test records.** Keep them out of every training and selection step. If the goal is to predict future claims, reserve a later period. If the same customer appears repeatedly, consider whether all of that customer's records should stay together.
2. **Reserve a comparison sample.** Use this sample to decide whether to adopt the ensemble. The records should resemble those the team will encounter in production. Keep them out of the AutoML search as well.
3. **Run AutoML on the remaining training records.** FLAML can use part of these records for its own internal validation. This is where it chooses the best trial and where the extension learns the voting weights.
4. **Compare the candidates on the comparison sample.** Apply the agreed metric to the same records for both models. Check response time and operating cost. Retain the single model if the ensemble falls short of the agreed improvement.
5. **Lock the choice and evaluate it on the final test records.** Report that result as the estimate of performance on new data. If you change the model after looking at those results, reserve another untouched sample for the next evaluation.

The examples here use randomly divided rows. If related records must stay together or time order matters, apply the appropriate split throughout the search and validation process. The current Caruana extension supports random holdout and ordinary cross-validation for independent rows.

## Run the examples locally

### Install from this checkout

The published results use Python 3.12. The project installs FLAML from [Microsoft's exact 3.1.0 revision](https://github.com/microsoft/FLAML/tree/5f950e814dcd1773e0fe0d4383c32da13586cdcd) because the version available from a package index can differ. The adapter depends on how that revision records individual trials. You need Git and an internet connection during installation. From the repository root on Linux or macOS, run the following commands.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
python -m pytest -q
```

The first two commands create and activate a separate Python environment. The third installs the library and the dependencies used to reproduce the studies. The last runs the automated checks. If you only need training and prediction, install with `python -m pip install -e .` instead.

### Configure standard FLAML stacking

This example uses only FLAML and scikit-learn. The key option is `ensemble=True`. The example passes a dictionary with `n_jobs=1` to enable that same stacking procedure while limiting the stack to one worker. The other options specify a small, repeatable search.

```python
from flaml import AutoML
from sklearn.datasets import load_diabetes
from sklearn.ensemble import StackingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_fit, X_check, y_fit, y_check = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42
)

automl = AutoML()
automl.fit(
    X_fit, y_fit,
    task="regression", metric="rmse",
    ensemble={"n_jobs": 1}, retrain_full=True,
    estimator_list=["rf", "extra_tree", "lgbm"],
    learner_selector="roundrobin", max_iter=15, time_budget=-1,
    eval_method="holdout", split_ratio=0.2,
    seed=42, n_jobs=1, verbose=0,
)

stack = automl.model
if not isinstance(stack, StackingRegressor):
    raise RuntimeError("No stack was built. Check which learners finished a trial.")

winner = stack.named_estimators_[automl.best_estimator]

def predict_single(rows):
    return winner.predict(automl.preprocess(rows))

single_error = root_mean_squared_error(y_check, predict_single(X_check))
stack_error = root_mean_squared_error(y_check, automl.predict(X_check))
use_stack = stack_error < single_error * 0.98
predict = automl.predict if use_stack else predict_single

print("Single and stack comparison errors", single_error, stack_error)
print("Selected model", "stack" if use_stack else "single")
print("Final test error", root_mean_squared_error(y_test, predict(X_test)))
```

The first split reserves 20% for the final test. The next reserves a quarter of the remaining 80%, giving another 20% of the original data for comparison. FLAML receives the remaining 60%. Its `holdout` setting uses a fraction of that training portion for internal validation.

The three learner names stand for random forest, Extra Trees and LightGBM. `roundrobin` gives them turns. `max_iter=15` limits the search to 15 trials and `time_budget=-1` removes the separate time limit. `seed=42` fixes the starting point for random choices.

The single component expects the same prepared columns that FLAML supplied during training. Calling `automl.preprocess` provides them. The stack receives raw rows through `automl.predict`, which handles that preparation internally. The line containing `0.98` implements our own requirement for an error reduction greater than 2%. FLAML leaves this choice to us. The example keeps both fitted candidates in memory.

In our run, the single model's comparison error was 54.62 and the stack's was 51.61. The reduction of about 5.5% cleared the 2% requirement. We chose the stack and measured a final test error of 52.72.

Run `python examples/compare_stacking.py` for the ten-round comparison above. That diagnostic records every strictly better score, including differences below 2%. Run `python verify_stacking.py` to inspect which model FLAML uses to combine the predictions under different settings.

### Train once and compare predictions

The extension uses one FLAML search for both the individual model and the vote. Here is a complete example using the same data split. We ask for the automatic decision and also inspect what each candidate would predict on the comparison rows.

```python
from sklearn.datasets import load_diabetes
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from flaml_ensemble import CaruanaAutoML

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_fit, X_check, y_fit, y_check = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42
)

model = CaruanaAutoML(strategy="auto").fit(
    X_fit, y_fit, task="regression", metric="rmse",
    max_iter=15, eval_method="holdout", split_ratio=0.2, seed=42,
)
print("Internal errors", model.single_score_, model.vote_score_)
print("Internal choice", model.chosen_strategy_)
for member in model.members_:
    print(member["trial_id"], member["learner"], member["count"], member["weight"])

errors = {}
for strategy in ("single", "vote"):
    predictions = model.predict(X_check, strategy=strategy)
    errors[strategy] = root_mean_squared_error(y_check, predictions)

choice = "vote" if errors["vote"] < errors["single"] * 0.98 else "single"
print("Comparison errors", errors)
print("Choice under the 2% rule", choice)
final_predictions = model.predict(X_test, strategy=choice)
print("Final test error", root_mean_squared_error(y_test, final_predictions))
```

The example displays two decisions. The **internal choice** uses the scores collected during the search. Calling `model.predict(X_test)` without an override would follow that decision because we requested `strategy="auto"`. The **2% rule** uses the separate comparison sample and explicitly passes its choice to the prediction call. Either prediction is available without training again. Every strategy fits both candidates, so choosing the single output saves prediction work but still incurs the cost of building the vote.

In our run, the single model's comparison error was 54.62 and the vote's was 54.29. The vote reduced the error by about 0.60%. That fell short of the 2% requirement, so we kept the single model. The printed weights also show how two trials from the same family can matter. Extra Trees trials 7 and 13 received 7/15 and 5/15 of the vote respectively. Exact scores and configurations can vary between runs.

For classification, use `task="classification"` and select a suitable metric. `model.predict_proba(rows)` returns one probability per class in the order shown by `model.classes_`. `model.predict(rows)` returns class labels. For ROC AUC, a higher score is better, so the error reduction rule in the examples must change. For instance, an absolute improvement above 0.001 requires `vote_auc > single_auc + 0.001`.

### Compare the three starting options

This example asks a different question from the previous one. We have already chosen the weighted vote and want to see whether changing the first trials improves it. We use the same training rows, comparison rows, scoring rule, seed and 15-trial limit for each option. We measure the entire call to `fit`, including selection and final training. The three searches together can use 45 trials. Once you have chosen an option, you can run that one search on its own.

```python
from time import perf_counter
from sklearn.datasets import load_diabetes
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from flaml_ensemble import CaruanaAutoML

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_fit, X_check, y_fit, y_check = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42
)

models = {}
errors = {}
for name in (None, "cost-three", "cost-six"):
    model = CaruanaAutoML(portfolio=name, strategy="vote")
    start = perf_counter()
    model.fit(
        X_fit, y_fit, task="regression", metric="rmse",
        max_iter=15, eval_method="holdout", split_ratio=0.2, seed=42,
    )
    seconds = perf_counter() - start
    models[name] = model
    errors[name] = root_mean_squared_error(y_check, model.predict(X_check))
    print(name or "Standard CFO", "starts", model.n_starts_, "trials", model.n_trials_,
          "seconds", round(seconds, 3), "comparison RMSE", round(errors[name], 3))

for trial in models["cost-six"].start_trials_:
    print(trial["trial_id"], trial["learner"], trial["effective"])

choice = None
for name in ("cost-three", "cost-six"):
    if errors[name] < 0.99 * errors[choice]:
        choice = name
print("Choice under the 1% rule", choice or "Standard CFO")
predictions = models[choice].predict(X_test)
print("Final test error", root_mean_squared_error(y_test, predictions))
```

The first three lines show the number of prepared starts and the total number of trials. Standard CFO shows zero prepared starts because FLAML chooses its own initial settings. The next six lines show the configurations actually used by the learners in the six-start run. Trial numbers start at zero. Match them to `members_` on the same model to see which starts contributed to the vote.

In this example we start with standard CFO. We switch to three starts if the comparison error falls by more than 1%, then apply the same rule to six starts against the current choice. In our run, the errors were 54.291, 52.333 and 52.326 respectively. Three starts cleared the threshold. Six gave a slightly lower error, but the additional improvement was only about 0.01%, so we kept three starts. We evaluated that choice once on the final test sample.

The 1% threshold illustrates a preference for leaving CFO more freedom when accuracy is similar. In a project with a firm deadline, first exclude options that take too long. Repeat the comparison with several seeds and representative data splits before adopting a small improvement. Keep the final test sample separate throughout that process.

## Can we improve the vote or reduce its cost?

The package now offers [eight optional changes](docs/ensemble-options.md). The simplest one speeds up the step that assigns votes to models. For example, use the following configuration with the same training settings as above.

```python
from flaml_ensemble import CaruanaAutoML, EnsembleOptions

model = CaruanaAutoML(options=EnsembleOptions(accelerated=True))
```

The accelerated selector chose exactly the same models, in the same order and with the same weights, across 1,242 previously recorded sets of trial predictions. In those measurements the selection step ran about 8.7 times as fast. Searching for models and training them again still takes time. In a separate six-dataset pilot the total time for the 18 complete fits fell from 9.62 seconds to 8.13 seconds.

Other options change what the vote learns. For example, the search can favor a model that corrects mistakes made by the current vote. We can also repeat the selection on different samples of the validation rows and average the resulting weights. This second approach improved two of the six tasks and tied on the other four under our practical thresholds. It increased total training time by 84% compared with the original vote. A cost policy can prefer a smaller vote when the difference in validation quality is acceptable.

The choice of stacking configuration mattered. The standard stack emitted a convergence warning in nine of twelve classification runs. In a separate check, we standardized the inputs of its final logistic regression and allowed more iterations. The warnings disappeared. Across four classification datasets, the bootstrap vote went from four wins against the standard stack to one win, one tie and two losses against this adjusted stack.

All these options are off by default. The [pilot results](results/improvements/REPORT.md) show which datasets benefited, which lost accuracy and how the votes compared with stacking. These datasets were already known to us. We held the number of trials constant and measured the time taken by each method. The independent classification study below follows up on the accelerated vote and the two stacking controls.

### What happened when we repeated the comparison on all 69 datasets?

The [69-dataset ablation](results/study69/REPORT.md) repeated the experiment with two test partitions and three seeds per dataset. We gave every method the same three starting configurations. First we held the search at 15 trials. Then we matched the total training time across the six fits of each dataset. The [interactive explorer](results/study69/explore.html) lets you compare the results by task and inspect individual datasets.

At 15 trials the accelerated vote reproduced the predictions of the original vote in all 414 comparisons and reduced total training time by 20.8%. With a common time allowance it could evaluate 31.7 configurations on average, compared with 23.1 for the original vote. In that time comparison it beat native stacking on 31 datasets, tied on 15 and lost on 23. Compared with a stack that standardized the inputs of its final logistic regression and allowed more iterations, the accelerated vote won 21 of 46 classification tasks, tied on 11 and lost on 14.

The larger experiment also changed our view of bootstrap voting. It helped on 18 datasets and hurt on 12 when both votes had 15 trials. When both received the same total training time, bootstrap voting helped on 11 and hurt on 25. The repeated selection and extra training left less time to explore new models.

For binary classification, include stacking in the comparison. For multiclass problems, the accelerated vote was particularly competitive. For regression, try both on the outcome you care about. No voting variant established a consistent advantage over stacking in the adjusted statistical tests. The panel was already familiar to us, so the results guide further experiments.

### Did the multiclass result hold up on new datasets?

We repeated the comparison on [36 previously unused classification datasets](results/confirm/REPORT.md), including 27 with three to twelve possible outcomes and nine with two outcomes. We chose the rules before training and checked the inputs against 113 earlier datasets. The [dataset register](results/confirm/DETAILS.md) explains what each prediction means. The [interactive explorer](results/confirm/explore.html) lets you compare the three methods on any of these tasks.

We wanted to know whether the extra time needed to train an ensemble improves the probabilities it gives us. Each method started with the same three configurations. For every dataset we used two test partitions and three random seeds. First we gave each method 15 attempts to find useful model settings. Then we let each use approximately the same total training time across its six fits.

At 15 trials the accelerated vote used about half the training time of native stacking. At the same total training time, the vote could evaluate about 33 configurations per fit on average across the 36 datasets. Native stacking evaluated 15. The time was balanced across six fits together. An individual fit could take longer or finish sooner.

The table below concerns the **27 multiclass datasets**. We measured how much probability each method gave to the outcome that actually happened. The measure is called log loss. Lower values are better. The vote won when it reduced a stack's loss by more than 1% and lost when it increased that loss by more than 1%. Smaller differences counted as ties.

| Budget | Comparison | Vote won | Tied | Stack won |
| --- | --- | ---: | ---: | ---: |
| 15 trials | Vote vs native stacking | 12 | 7 | 8 |
| 15 trials | Vote vs stacking with standardized logistic regression | 11 | 9 | 7 |
| Same total fit time | Vote vs native stacking | 14 | 6 | 7 |
| Same total fit time | Vote vs stacking with standardized logistic regression | 14 | 7 | 6 |

The vote had the lowest average loss, helped considerably by its performance on the ECG diagnosis dataset. On leaf species identification both stacks were better. At matched time the vote beat both stacks on 12 of the 27 datasets. The two sets of 14 wins in the table overlap only partly.

**For a multiclass application, include accelerated voting in the comparison with native stacking.** The results support keeping the choice open. None of the four comparisons met all the requirements we set for claiming a general advantage. On the nine binary datasets the vote recorded five wins, one tie and three losses against each stack under each budget, using ROC AUC to measure how well the methods ranked positive cases. This smaller group gives limited evidence. We did not test regression or compare against a single model in this study.

### Can better weights stop a vote from losing to the best single model?

We revisited all [105 datasets](results/study105/sources.csv) from the two studies above. A vote can lose for two different reasons. The search may have missed a useful combination, or a combination that looked reliable on the validation records may work less well on new records. Giving the optimizer finer control over the weights addresses the first problem. Evaluating each proposed configuration on two additional partitions of the training data gives us more evidence about the second.

With 15 configurations, learning continuous weights improved on the original vote on four datasets, tied on 101 and lost on none by our practical thresholds. Keeping the original selection rule and repeating validation instead produced 39 wins, 54 ties and 12 losses. The repeated vote also beat the best single model on 71 datasets, tied on 27 and lost on seven. The best single model here is the one selected using validation. We never choose a model by looking at the test answers.

The additional checks take time. With the same total training time across six fits per dataset, the repeated vote tried about 12 configurations per fit. The accelerated vote with one validation partition tried about 32. The repeated vote then won on 24 datasets, tied on 42 and lost on 39 against the accelerated vote. For a short training window we would keep accelerated Caruana as the first voting option to try. If the set of configurations is fixed and more training time is available, repeated validation is worth testing.

The [105-dataset report](results/study105/REPORT.md) explains when returning to a single model helped, when it hurt and what happened against native stacking. The [complete tables](results/study105/TABLES.md) and [interactive explorer](results/study105/explore.html) include all 13 procedures. These experiments use previously studied datasets and remain in the benchmark code.

### Can we save time by checking only the most promising configurations again?

We tested [five ways to narrow the list](results/shortlist/REPORT.md) on the same 105 datasets. In the main experiment, FLAML completed its usual search. We ranked the proposed configurations by how well each performed on the first validation sample. Only the five highest-ranked candidates were trained again on two additional partitions. Caruana then chose a vote from that smaller group using all three validation results.

With 15 search trials this saved 35.2% of total training time compared with checking every candidate again. Restricting the list came at a cost. The five-candidate procedure won on nine datasets, tied on 60 and lost on 36 against repeated validation of all candidates. In 515 of the 630 individual fits, it excluded at least one model that the unrestricted vote would have used.

With the same total training time, checking five candidates allowed the search to try 21.35 configurations per fit on average, compared with 11.75 for checking all of them and 32.30 for accelerated Caruana on the original validation sample. Against accelerated Caruana, the five-candidate method won on 23 datasets, tied on 47 and lost on 35. We would keep accelerated Caruana as the first vote to try for a short training window.

There is also a way to choose the five candidates by their contribution to a preliminary vote. A model can be helpful in combination even when its individual score is modest. This alternative won more often than ranking by individual score under both budgets. The [full tables](results/shortlist/TABLES.md) and [interactive explorer](results/shortlist/explore.html) show the results for all 18 procedures. These shortlist methods remain research options in the benchmark.

### Can a weaker individual model help on the records that the first vote gets wrong?

We tested [adaptive screening on the same 105 datasets](results/adaptive/REPORT.md). It starts with a preliminary accelerated Caruana vote, reserves three places for the candidates with the highest weights and looks for additional models that improve predictions on different validation records. The procedure gives extra attention to the quarter of records with the largest errors and takes the observed cost of each trial into account. It checks between three and ten candidates on two additional partitions. The final vote has one set of weights for all future records.

With 15 proposals, the adaptive method chose 6.81 candidates on average and saved 28.1% of the training time required to repeat validation on all 15. It beat the ordinary accelerated vote on 34 datasets, tied on 57 and lost on 14. It lost more often than it won against checking every candidate again.

At matched training time, the adaptive vote won on 50 datasets, tied on 25 and lost on 30 against native FLAML stacking. It won on 35, tied on 50 and lost on 20 against unrestricted repeated validation. Both comparisons met the prespecified statistical criteria, although the stacking result was sensitive to individual datasets. Against the ordinary accelerated vote it recorded 26 wins, 46 ties and 33 losses. We would still try the ordinary accelerated vote first under a tight time limit.

The [complete tables](results/adaptive/TABLES.md) and [interactive explorer](results/adaptive/explore.html) include 23 methods. The adaptive procedures are research code. The comparison with a list of the same size chosen by the first vote's weights did not show a clear predictive advantage for the error-based rule at 15 trials. We then evaluated the complete adaptive procedure on a separate panel.

### Did adaptive validation help on 50 new datasets?

We froze the method and tested it on [50 previously unused datasets](results/prospective/SOURCES.md). This sample includes 24 multiclass problems, 14 binary problems and 12 regression problems. We used two test partitions and three search seeds per dataset. One comparison gave each method exactly 15 search trials. A second comparison let each method complete as many trials as its share of the total training time allowed. We matched the sum of the six training times on each dataset. Individual fits could take different amounts of time.

Consider the choice between trying another model and checking an existing model on another sample. With 15 trials, the adaptive procedure checked 7.54 candidates again on average. This saved 25.8% of the training time needed to check all 15 again. At matched training time, adaptive validation averaged 18.46 search trials, checking everything again allowed 11.97 trials, and accelerated Caruana without extra validation averaged 32.59.

The table reports wins, practical ties and losses for the adaptive vote. Each dataset contributes one result after averaging the six test scores. A win requires an AUC gain above 0.001 or a reduction above 1% in log loss or root mean squared error. The opposite change counts as a loss. Smaller differences are practical ties.

| Adaptive vote compared with | 15 trials, wins / ties / losses | Matched training time, wins / ties / losses |
| --- | --- | --- |
| Best individual model | 36 / 12 / 2 | 31 / 14 / 5 |
| Original Caruana | 14 / 29 / 7 | 12 / 25 / 13 |
| Accelerated Caruana | 14 / 29 / 7 | 13 / 24 / 13 |
| Validation repeated for every candidate | 3 / 39 / 8 | 19 / 26 / 5 |
| Native FLAML stacking | 22 / 10 / 18 | 25 / 11 / 14 |
| Stacking with standardized logistic regression, classification only | 18 / 7 / 13 | 17 / 8 / 13 |

**I would still try accelerated Caruana first when training time is limited.** The adaptive method improved on the best single model under both budgets. At matched time, it also improved on repeating validation for every trial, although this finding was sensitive to the mix of datasets. Its advantage over native stacking on the earlier 105 problems remained uncertain on these new data. The two forms of stacking and the ordinary accelerated vote remain useful alternatives.

The [independent study report](results/prospective/REPORT.md) explains the uncertainty, the behavior on each problem type and the implications for FLAML. The [full tables](results/prospective/TABLES.md) and [offline explorer](results/prospective/explore.html) let you compare any eligible pair. The adaptive procedure remains available in the benchmark code. The FLAML pull request adds the accelerated weighted vote and includes a guide to choosing between voting, stacking and the single search winner. [FLAML PR #1831](https://github.com/microsoft/FLAML/pull/1831)

## Technical reference

The [adapter](flaml_ensemble/automl.py) records predictions while FLAML is training. A saved single model alone lacks the other trial predictions needed to reconstruct a vote. The extension supports dense tables supplied as pandas data frames or NumPy arrays with one target value per row. It trains locally, one trial at a time.

| Option | Meaning |
| --- | --- |
| `options` | Pass [`EnsembleOptions`](docs/ensemble-options.md) to enable specific changes. Omit it for the original search and vote. |
| `portfolio` | Set this on `CaruanaAutoML`. Omit it or use `None` for standard CFO. Use `"cost-three"` or `"cost-six"` for prepared starts. |
| `eval_method="holdout"` | Keep one internal validation sample. Use `split_ratio` to set its fraction. |
| `eval_method="cv"` | Rotate the validation sample through several folds. `n_splits` sets their number. This gives validation predictions for more records and requires more training. |
| `max_iter` | Limit the number of search trials, including prepared starts. The default is 15. The minimum is 2 with standard CFO, 3 with three starts and 6 with six starts. |
| `max_candidates` | Limit the trial predictions kept for selection. The default is 50. More candidates require more memory. |
| `iterations` | Limit the number of selections, including repeats. The default is the smaller of 15 and `max_iter`. |
| `time_budget` | Limit the search in seconds. Allow extra time for combination and final training. |
| `n_starts_` and `n_trials_` | Inspect how many prepared starts and how many total trials finished. |
| `start_trials_` | Inspect each prepared trial. `requested` holds the portfolio values, `dispatched` holds the settings sent by CFO and `effective` holds the settings recorded after training. A learner may finish with fewer trees than requested. |
| `members_` | Inspect each selected trial's identifier, algorithm, settings, selection count and weight. |
| `trajectory_` and `selection_positions_` | Inspect the entire sequence of choices and how many of the first choices were retained. |

Supported classification measures are `log_loss`, `accuracy`, `macro_f1`, `micro_f1` and, for two classes, `roc_auc` and `ap`. Regression supports `rmse`, `mse`, `mae` and `r2`. When the metric is left on automatic, the extension uses ROC AUC for two classes, log loss for multiple classes and R² for regression. The examples explicitly request RMSE to report errors in the outcome's original units.

Additional search controls include `estimator_list`, `seed`, `n_jobs`, `sample_weight`, `learner_selector`, `verbose`, `log_file_name`, `starting_points`, `custom_hp`, `hpo_method` and `early_stop`. The extension uses the full training sample, disables class augmentation and label overlap, and retrains the selected configurations. FLAML fits common preprocessing on the input to `fit` before its inner split. Keep all comparison and test records outside that call.

### Limits on prepared starts

The prepared lists use `estimator_list=["rf", "extra_tree", "lgbm"]` in that order, `learner_selector="roundrobin"` and CFO. The defaults already provide these settings. You can also specify `hpo_method="cfo"` explicitly. To pass your own `starting_points`, change the learners or use a different optimizer, leave `portfolio=None`.

FLAML determines the permitted settings from the training data and any limits you supply through `custom_hp`. For example, a small training set can make 32 leaves unavailable. If a prepared value is outside the permitted range, the extension identifies the learner and setting before training begins. Use standard CFO to let FLAML choose values that fit your data.

With `portfolio="cost-six"` and `max_iter=6`, every trial is a prepared start. Increase the limit to let CFO explore further. A time limit or an early stop can end a search before the list is complete. If the search returns a usable model, the extension warns you about the incomplete list and selects from the available valid candidates. Check `n_starts_` before treating that run as a full portfolio comparison.

### Reproduce the benchmark

The published studies check the exact training code used to collect their results. For those checks, [open the archived revision in a separate directory](docs/reproduction.md#use-the-training-code-that-produced-the-published-results). Use the current checkout for the new portfolio options.

Start with the [independent 60-dataset study](results/independent/REPORT.md#reproduce-or-inspect) for the current results. The [original 20-dataset study](results/REPORT.md) used 15 trials and counted even very small changes. Its [reproduction instructions](docs/reproduction.md#reproduce-the-benchmark) explain how to rebuild the results from saved runs or train again.

### Reproduce the matched-time study

The [earlier timing study](results/multiseed/REPORT.md) compared three methods on 20 datasets and three search seeds. Its [instructions](docs/reproduction.md#reproduce-the-matched-time-study) explain how to check the full training cost, including the work that happens after the search.

### Reproduce the external validation

A [separate study on nine additional datasets](results/validation/REPORT.md) repeated that comparison under several time limits. The [instructions](docs/reproduction.md#reproduce-the-external-validation) cover the published partitions, the timing checks and the separate follow-up measurement.
