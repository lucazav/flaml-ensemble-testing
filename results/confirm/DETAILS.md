# What was predicted and how each method performed

[Study findings](REPORT.md) · [Interactive comparison](explore.html) · [Full source manifest](frozen.json)

Each entry links to the source documentation. The number of rows refers to the table after the stated filters. The overlap count covers all ten partitions and counts held-out rows whose predictor values also occur in their training partition. Only folds 0 and 5 entered the experiment.

Each score is a mean over six fits. The first score column uses 15 trials per fit. The second uses the measured time allocation. Seconds are summed over the six fits. The warning columns count convergence warnings. Times in this register include all allocations, even if a pair missed the 5% tolerance.

## Multiclass classification

Scores show log loss, lower is better.

### d01 · [Barmose Excavated Artifact Type](https://vincentarelbundock.github.io/Rdatasets/doc/archdata/BarmoseI.pp.html)

Rdatasets · 460 rows · 2 predictors · 9 classes · 16 rows in the smallest class

Classify physical artifacts from the Barmose I excavation using their location coordinates. Remove the numeric copy of the label. Retain the nine recorded artifact types represented by at least 12 objects. The task describes this site.

The target column is `Label`. We used stratified folds with seed 701. The overlap count was 6.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.75948 | 1.75951 | 0.950 | 1.433 | 25.33 | 0 | 0 |
| Native stack | 1.85694 | 1.85694 | 1.424 | 1.424 | 15.00 | 6 | 6 |
| Scaled stack | 2.52662 | 2.52662 | 1.377 | 1.416 | 16.17 | 0 | 0 |

### d02 · [French Medieval Glass Artifact Type](https://vincentarelbundock.github.io/Rdatasets/doc/folio/verre.html)

Rdatasets · 332 rows · 10 predictors · 4 classes · 27 rows in the smallest class

Classify the archaeological artifact form from measured chemical composition. Use the first measurement per site and sample code. Exclude identifiers, age, period, and visual descriptions. Retain the four recorded artifact types with at least 12 distinct samples.

The target column is `Type`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.73840 | 0.73810 | 1.010 | 1.566 | 23.67 | 0 | 0 |
| Native stack | 0.76265 | 0.76265 | 1.559 | 1.559 | 15.00 | 6 | 6 |
| Scaled stack | 0.85560 | 0.85560 | 1.622 | 1.560 | 14.33 | 0 | 0 |

### d03 · [Steak Doneness Preference](https://vincentarelbundock.github.io/Rdatasets/doc/fivethirtyeight/steak_survey.html)

Rdatasets · 432 rows · 12 predictors · 5 classes · 23 rows in the smallest class

Predict a respondent’s recorded preference for steak doneness in the 2014 FiveThirtyEight survey. Keep respondents who supplied one of the five preferences and exclude their ID and the preceding question about whether they eat steak.

The target column is `steak_prep`. We used stratified folds with seed 701. The overlap count was 34.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.41431 | 1.41278 | 1.128 | 2.593 | 37.17 | 0 | 0 |
| Native stack | 1.39138 | 1.39138 | 2.584 | 2.584 | 15.00 | 0 | 0 |
| Scaled stack | 1.42171 | 1.42171 | 2.594 | 2.594 | 15.00 | 0 | 0 |

### d04 · [LEGO Set Theme](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/lego_population.html)

Rdatasets · 703 rows · 10 predictors · 12 classes · 26 rows in the smallest class

Predict the published theme from product specifications, prices, and packaging. Use the first listing for each set name and retain the 12 most represented recorded themes after grouping. Exclude product identifiers and the brick-size category that directly identifies the Duplo scale.

The target column is `theme`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.09550 | 1.02742 | 1.590 | 3.911 | 39.83 | 0 | 0 |
| Native stack | 1.20537 | 1.20537 | 3.910 | 3.910 | 15.00 | 0 | 0 |
| Scaled stack | 1.26093 | 1.26093 | 3.896 | 3.896 | 15.00 | 0 | 0 |

### d05 · [Mayo Biliary Cholangitis Histology Stage](https://vincentarelbundock.github.io/Rdatasets/doc/survival/pbc.html)

Rdatasets · 412 rows · 15 predictors · 4 classes · 21 rows in the smallest class

Predict recorded liver histology stages 1–4 using demographic and clinical measurements. Keep one record per patient with known histology. Exclude patient ID, assigned treatment, and event status and duration measured during follow-up.

The target column is `stage`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.09556 | 1.09250 | 1.204 | 2.592 | 40.33 | 0 | 0 |
| Native stack | 1.09628 | 1.09628 | 2.598 | 2.598 | 15.00 | 0 | 0 |
| Scaled stack | 1.12354 | 1.12354 | 2.602 | 2.602 | 15.00 | 0 | 0 |

### d06 · [California Household Heating System Choice](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Heating.html)

Rdatasets · 900 rows · 14 predictors · 5 classes · 50 rows in the smallest class

Predict the installed heating system from household characteristics and the installation and operating costs of each available system. Remove the case identifier and redundant derived cost ratios.

The target column is `depvar`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.15212 | 1.15301 | 1.703 | 4.010 | 44.67 | 0 | 0 |
| Native stack | 1.13215 | 1.13215 | 4.036 | 4.036 | 15.00 | 0 | 0 |
| Scaled stack | 1.14139 | 1.13979 | 3.880 | 4.048 | 16.83 | 0 | 0 |

### d07 · [British Election 2001 Reported Vote](https://vincentarelbundock.github.io/Rdatasets/doc/carData/BEPS.html)

Rdatasets · 1,525 rows · 9 predictors · 3 classes · 343 rows in the smallest class

Predict the party a respondent reported voting for in the 2001 British general election. The public tabulation already covers Labour, Conservative and Liberal Democrat voters. Interview responses describe retrospective associations.

The target column is `vote`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.76559 | 0.75581 | 1.412 | 3.446 | 42.67 | 0 | 0 |
| Native stack | 0.76598 | 0.76598 | 3.458 | 3.458 | 15.00 | 0 | 0 |
| Scaled stack | 0.76370 | 0.76716 | 3.546 | 3.478 | 15.00 | 0 | 0 |

### d08 · [Lending Club Loan Status](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/loans_full_schema.html)

Rdatasets · 9,993 rows · 48 predictors · 5 classes · 38 rows in the smallest class

Predict recorded loan status from information available at application or origination. Exclude employer title and all payment or balance fields measured during follow-up. Retain the five original status categories with at least 12 loans.

The target column is `loan_status`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.27871 | 0.27900 | 10.532 | 23.267 | 34.67 | 0 | 0 |
| Native stack | 0.28304 | 0.28304 | 23.402 | 23.402 | 15.00 | 0 | 0 |
| Scaled stack | 0.28072 | 0.28072 | 23.758 | 23.349 | 14.67 | 0 | 0 |

### d09 · [Acute Coronary Syndrome Diagnosis](https://vincentarelbundock.github.io/Rdatasets/doc/CardioDataSets/acs_patients_df.html)

Rdatasets · 857 rows · 13 predictors · 3 classes · 153 rows in the smallest class

Classify three recorded acute coronary syndrome diagnoses using demographic variables, clinical risk factors, and lipid measurements. Exclude the procedural access route, shock and ejection fraction. The source is the moonBook acute coronary syndrome patient series.

The target column is `Dx`. We used stratified folds with seed 701. The overlap count was 10.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.98103 | 0.97904 | 1.278 | 2.948 | 39.00 | 0 | 0 |
| Native stack | 0.99458 | 0.99458 | 2.936 | 2.936 | 15.00 | 0 | 0 |
| Scaled stack | 0.99578 | 0.99579 | 2.908 | 2.930 | 15.33 | 0 | 0 |

### d10 · [Cannes Competition Film Language](https://vincentarelbundock.github.io/Rdatasets/doc/gt/films.html)

Rdatasets · 1,066 rows · 3 predictors · 12 classes · 22 rows in the smallest class

Predict the documented film language from production countries, festival year and the reported runtime. Retain monolingual films in the 12 most represented recorded languages. Exclude film and person identifiers, and titles that reveal the language.

The target column is `languages`. We used stratified folds with seed 701. The overlap count was 10.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.50197 | 0.43113 | 1.411 | 3.604 | 44.17 | 0 | 0 |
| Native stack | 0.48989 | 0.48989 | 3.591 | 3.591 | 15.00 | 0 | 0 |
| Scaled stack | 0.48438 | 0.48990 | 3.768 | 3.562 | 14.17 | 0 | 0 |

### d11 · [Hamilton Neurocognitive Diagnostic Group](https://vincentarelbundock.github.io/Rdatasets/doc/heplots/NeuroCog.html)

Rdatasets · 242 rows · 9 predictors · 3 classes · 39 rows in the smallest class

Classify the recorded psychiatric diagnostic group from measurements of cognitive function. Clinical diagnoses were established by structured interviews. Each row represents one participant.

The target column is `Dx`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.81368 | 0.81858 | 0.876 | 2.134 | 39.33 | 0 | 0 |
| Native stack | 0.88520 | 0.88520 | 2.133 | 2.133 | 15.00 | 0 | 0 |
| Scaled stack | 0.94834 | 0.94767 | 2.066 | 2.116 | 16.00 | 0 | 0 |

### d12 · [HHS Reported Health Data Breach Type](https://vincentarelbundock.github.io/Rdatasets/doc/crimedatasets/CyberSecurityBreaches_df.html)

Rdatasets · 966 rows · 5 predictors · 6 classes · 41 rows in the smallest class

Predict the incident type in historical US Department of Health and Human Services reports. Use the first report per covered entity and retain the six well-represented single incident categories. Remove entity names, submission dates and narrative descriptions.

The target column is `Type.of.Breach`. We used stratified folds with seed 701. The overlap count was 10.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.09539 | 1.08776 | 1.185 | 2.672 | 38.17 | 0 | 0 |
| Native stack | 1.10687 | 1.10687 | 2.671 | 2.671 | 15.00 | 0 | 0 |
| Scaled stack | 1.10247 | 1.10628 | 2.770 | 2.666 | 14.33 | 0 | 0 |

### d13 · [Kenyon Goldenrod Gall Fate](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/Goldenrod.html)

Rdatasets · 723 rows · 3 predictors · 4 classes · 58 rows in the smallest class

Classify the observed fate of goldenrod galls in the 2003 collection from gall and stem measurements. Exclude all fields from the 2004 collection. Keep beetle present, early death, live fly larva and live wasp, the four adequately represented known fates.

The target column is `Fate03`. We used stratified folds with seed 701. The overlap count was 10.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.69499 | 0.68167 | 0.878 | 1.406 | 26.83 | 0 | 0 |
| Native stack | 0.65801 | 0.65801 | 1.407 | 1.407 | 15.00 | 6 | 6 |
| Scaled stack | 0.67023 | 0.66663 | 1.471 | 1.409 | 14.00 | 0 | 0 |

### d14 · [Flavia Leaf Species](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/leaf_id_flavia.html)

Rdatasets · 797 rows · 58 predictors · 12 classes · 62 rows in the smallest class

Classify leaf specimens collected in Nanjing using tabular shape, color and texture features computed from each leaf image. Retain the 12 most represented species. Each row describes a different leaf specimen. The public table has no donor-plant identifiers.

The target column is `species`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.07664 | 0.07723 | 2.497 | 5.368 | 28.33 | 0 | 0 |
| Native stack | 0.04442 | 0.04442 | 5.386 | 5.386 | 15.00 | 0 | 0 |
| Scaled stack | 0.00459 | 0.00459 | 5.455 | 5.377 | 14.67 | 0 | 0 |

### d15 · [MLB 2018 Fielding Position](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/mlb_players_18.html)

Rdatasets · 609 rows · 16 predictors · 8 classes · 58 rows in the smallest class

Classify one of eight recorded fielding positions for non-pitching players using their regular-season batting statistics. Use the first record per player name and exclude player and team identifiers. Pitchers and designated hitters are outside the fielding-role task.

The target column is `position`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.88291 | 1.88829 | 1.495 | 2.193 | 25.50 | 0 | 0 |
| Native stack | 1.90671 | 1.90671 | 2.180 | 2.180 | 15.00 | 6 | 6 |
| Scaled stack | 2.06233 | 2.07158 | 2.044 | 2.176 | 16.83 | 0 | 0 |

### d16 · [Medicare Survey Self-Rated Health](https://vincentarelbundock.github.io/Rdatasets/doc/AER/NMES1988.html)

Rdatasets · 4,406 rows · 18 predictors · 3 classes · 343 rows in the smallest class

Predict the three original self-rated health categories among older Medicare beneficiaries in the 1987–1988 National Medical Expenditure Survey. Predictors describe medical utilization, health conditions and demographics recorded in the cross-sectional extract.

The target column is `health`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.52793 | 0.52505 | 3.427 | 7.088 | 36.83 | 0 | 0 |
| Native stack | 0.52744 | 0.52744 | 7.094 | 7.094 | 15.00 | 0 | 0 |
| Scaled stack | 0.52165 | 0.52269 | 8.732 | 7.057 | 11.83 | 0 | 0 |

### d17 · [US Stated Vehicle Choice](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Car.html)

Rdatasets · 4,654 rows · 69 predictors · 6 classes · 269 rows in the smallest class

Predict which of six documented vehicle propositions an individual chose in a US survey. The outcomes are stated choices made by actual respondents. The predictors describe all offered alternatives and basic respondent circumstances.

The target column is `choice`. We used stratified folds with seed 701. The overlap count was 407.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.50961 | 1.50834 | 8.761 | 20.881 | 39.50 | 0 | 0 |
| Native stack | 1.51660 | 1.51660 | 20.835 | 20.835 | 15.00 | 0 | 0 |
| Scaled stack | 1.52231 | 1.52228 | 21.300 | 20.769 | 14.17 | 0 | 0 |

### d18 · [Restaurant Bill Service Day](https://vincentarelbundock.github.io/Rdatasets/doc/reshape2/tips.html)

Rdatasets · 244 rows · 6 predictors · 4 classes · 19 rows in the smallest class

Classify the service day from recorded check amounts, meal period and party characteristics. The observations are 244 bills recorded by one waiter at one US restaurant. The source does not identify returning patrons.

The target column is `day`. We used stratified folds with seed 701. The overlap count was 2.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.72519 | 0.70182 | 0.840 | 2.051 | 40.00 | 0 | 0 |
| Native stack | 0.75712 | 0.75712 | 2.065 | 2.065 | 15.00 | 0 | 0 |
| Scaled stack | 0.74239 | 0.74692 | 2.169 | 2.057 | 14.83 | 0 | 0 |

### o01 · [Midwest survey census region](https://www.openml.org/d/42532)

OpenML · 2,494 rows · 25 predictors · 9 classes · 94 rows in the smallest class

Predict the respondent’s reported census region from demographics and perceptions of which states count as Midwestern. Remove the geographic identifier and the free-text description of the respondent’s location. Retain all 2,494 respondents with a reported census region.

The target column is `Location_(Census_Region)`. We used stratified folds with seed 701. The overlap count was 54.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 1.56544 | 1.55992 | 3.362 | 7.451 | 35.00 | 0 | 0 |
| Native stack | 1.56603 | 1.56603 | 7.463 | 7.463 | 15.00 | 0 | 0 |
| Scaled stack | 1.57494 | 1.57494 | 7.474 | 7.474 | 15.00 | 0 | 0 |

### o02 · [Tech workplace remote-work frequency](https://www.openml.org/d/46720)

OpenML · 1,433 rows · 37 predictors · 3 classes · 333 rows in the smallest class

Predict reported never, sometimes or always working remotely in the 2016 Open Sourcing Mental Illness survey. Use employment setting and policy responses. Exclude work and home locations, free-text responses, job titles, age, gender and personal diagnosis or treatment fields.

The target column is `remote_work`. We used published folds. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.94711 | 0.94533 | 2.277 | 5.273 | 39.83 | 0 | 0 |
| Native stack | 0.94307 | 0.94307 | 5.258 | 5.258 | 15.00 | 0 | 0 |
| Scaled stack | 0.93979 | 0.93979 | 5.220 | 5.220 | 15.00 | 0 | 0 |

### o03 · [Baseball Hall of Fame election route](https://www.openml.org/d/454)

OpenML · 1,340 rows · 16 predictors · 3 classes · 57 rows in the smallest class

One row per player from Cochran’s historical career table. Classify no induction, election by the Baseball Writers Association of America, or selection by the Old Timers or Veterans Committee. Use career statistics recorded independently of the election route. Remove the player name.

The target column is `Hall_of_Fame`. We used published folds. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.15579 | 0.15503 | 1.542 | 3.736 | 38.00 | 0 | 0 |
| Native stack | 0.15940 | 0.15940 | 3.713 | 3.713 | 15.00 | 0 | 0 |
| Scaled stack | 0.15896 | 0.15896 | 3.692 | 3.692 | 15.00 | 0 | 0 |

### o04 · [E. coli protein localization](https://www.openml.org/d/40671)

OpenML · 327 rows · 7 predictors · 5 classes · 20 rows in the smallest class

Use the published five-class PMLB snapshot of experimentally annotated E. coli protein locations. The snapshot contains one feature vector per protein and omits the three rare locations present in the original UCI table. This bacterial collection is distinct from the separate yeast corpus.

The target column is `class`. We used published folds. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.34125 | 0.34326 | 0.802 | 1.288 | 26.83 | 0 | 0 |
| Native stack | 0.33312 | 0.33312 | 1.297 | 1.297 | 15.00 | 0 | 0 |
| Scaled stack | 0.29020 | 0.28817 | 1.225 | 1.290 | 16.17 | 0 | 0 |

### u01 · [Horse Colic Outcome](https://archive.ics.uci.edu/dataset/47/horse+colic)

UCI · 306 rows · 20 predictors · 3 classes · 46 rows in the smallest class

University of Guelph equine hospital records. Predict the recorded lived, died, or euthanized disposition from examination findings. Exclude all encounters that share a hospital number, encounters lacking an outcome, and post-treatment and pathology variables. The LIAC mirror preserves hospital identifiers until the subject check.

The target column is `outcome`. We used stratified folds with seed 701. The overlap count was 3.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.72969 | 0.72897 | 1.195 | 2.981 | 38.17 | 0 | 0 |
| Native stack | 0.71711 | 0.71711 | 2.969 | 2.969 | 15.00 | 0 | 0 |
| Scaled stack | 0.71597 | 0.71597 | 3.092 | 2.949 | 14.00 | 0 | 0 |

### u02 · [Forensic Glass Types](https://archive.ics.uci.edu/dataset/42/glass+identification)

UCI · 205 rows · 9 predictors · 5 classes · 13 rows in the smallest class

Evett and Spiehler forensic specimens described by refractive index and chemical composition. Keep the five original types with at least twelve specimens and exclude the nine tableware specimens. The LIAC mirror drops the original specimen serial number. Distinct from the French medieval glass collection.

The target column is `Type`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.69005 | 0.66026 | 0.804 | 1.364 | 26.17 | 0 | 0 |
| Native stack | 0.89289 | 0.89289 | 1.367 | 1.367 | 15.00 | 6 | 6 |
| Scaled stack | 1.01122 | 1.01122 | 1.367 | 1.367 | 15.00 | 0 | 0 |

### u04 · [Cardiologist ECG Diagnosis](https://archive.ics.uci.edu/dataset/5/arrhythmia)

UCI · 429 rows · 87 predictors · 8 classes · 13 rows in the smallest class

Guvenir ECG corpus with one multi-lead recording per patient and the cardiologist diagnosis. Keep the eight original diagnosis labels with at least twelve observations. Retain the patient and whole-ECG summary measurements and the duration and intrinsic-deflection measurements across all twelve leads. Omit the remaining lead blocks. The source does not publish patient identifiers.

The target column is `class`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.94802 | 0.94761 | 2.283 | 3.707 | 23.83 | 0 | 0 |
| Native stack | 2.35046 | 2.35046 | 3.690 | 3.690 | 15.00 | 6 | 6 |
| Scaled stack | 1.80539 | 1.81460 | 3.764 | 3.708 | 14.50 | 0 | 0 |

### u05 · [Garvan Thyroid Function](https://archive.ics.uci.edu/dataset/102/thyroid+disease)

UCI · 7,200 rows · 7 predictors · 3 classes · 166 rows in the smallest class

Clinical thyroid-function records from the original ANN train and test files. Preserve the three diagnosis labels. Retain the six continuous intake and assay measurements and sex, and discard the remaining binary history, medication, and referral flags. The released ANN records have no patient identifiers.

The target column is `f21`. We used stratified folds with seed 701. The overlap count was 172.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.03164 | 0.03080 | 1.650 | 3.063 | 26.83 | 0 | 0 |
| Native stack | 0.02784 | 0.02784 | 3.039 | 3.039 | 15.00 | 0 | 0 |
| Scaled stack | 0.02915 | 0.02845 | 3.115 | 3.034 | 14.33 | 0 | 0 |

### u06 · [BRFSS 2015 Diabetes Status](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)

UCI · 10,000 rows · 21 predictors · 3 classes · 170 rows in the smallest class

2015 CDC Behavioral Risk Factor Surveillance System telephone survey, distinct from the inpatient Diabetes 130 US hospitals and Pima cohorts. Use the three original self-reported diagnosis categories from the published three-class table. Select 10,000 survey records without labels using the fixed RNG seed 2026. Preserve any exact predictor duplicates for the standard fold-overlap check.

The target column is `Diabetes_012`. We used stratified folds with seed 701. The overlap count was 215.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.39927 | 0.39796 | 4.754 | 7.684 | 26.17 | 0 | 0 |
| Native stack | 0.40213 | 0.40213 | 7.686 | 7.686 | 15.00 | 6 | 6 |
| Scaled stack | 0.39640 | 0.39659 | 7.268 | 7.653 | 16.00 | 0 | 0 |

## Binary classification

Scores show ROC AUC, higher is better.

### d19 · [Boston Mortgage Application Denial](https://vincentarelbundock.github.io/Rdatasets/doc/AER/HMDA.html)

Rdatasets · 2,380 rows · 13 predictors · 2 classes · 285 rows in the smallest class

Predict the recorded decision on a mortgage application in the historical Boston Federal Reserve sample, using documented applicant and application characteristics.

The target column is `deny`. We used stratified folds with seed 701. The overlap count was 6.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.83361 | 0.83445 | 1.310 | 2.610 | 32.50 | 0 | 0 |
| Native stack | 0.83110 | 0.83110 | 2.615 | 2.615 | 15.00 | 0 | 0 |
| Scaled stack | 0.83185 | 0.83185 | 2.636 | 2.636 | 15.00 | 0 | 0 |

### d20 · [Bangladesh Arsenic Well Switching](https://vincentarelbundock.github.io/Rdatasets/doc/carData/Wells.html)

Rdatasets · 3,020 rows · 4 predictors · 2 classes · 1,283 rows in the smallest class

Predict whether a household switched drinking-water wells following an arsenic screening project, using the old well measurements and household survey responses.

The target column is `switch`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.67008 | 0.66881 | 1.049 | 2.293 | 29.50 | 0 | 0 |
| Native stack | 0.67563 | 0.67563 | 2.303 | 2.303 | 15.00 | 0 | 0 |
| Scaled stack | 0.67357 | 0.67357 | 2.284 | 2.309 | 15.17 | 0 | 0 |

### d21 · [OpenIntro Inbox Spam](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/email.html)

Rdatasets · 3,921 rows · 18 predictors · 2 classes · 367 rows in the smallest class

Classify incoming mail using message characteristics from a single inbox in early 2012. Exclude exact timestamps and the sent-email history indicator. This inbox is independent of the historical Spambase corpus.

The target column is `spam`. We used stratified folds with seed 701. The overlap count was 190.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.89732 | 0.90330 | 1.600 | 3.228 | 34.67 | 0 | 0 |
| Native stack | 0.89614 | 0.89614 | 3.230 | 3.230 | 15.00 | 0 | 0 |
| Scaled stack | 0.89568 | 0.89568 | 3.198 | 3.232 | 15.33 | 0 | 0 |

### d22 · [Post-ERCP Pancreatitis Trial Outcome](https://vincentarelbundock.github.io/Rdatasets/doc/medicaldata/indo_rct.html)

Rdatasets · 602 rows · 29 predictors · 2 classes · 79 rows in the smallest class

Predict the recorded occurrence of pancreatitis after ERCP from participant and procedure characteristics and assigned treatment. Each randomized participant appears once. Exclude the subject ID, subsequent bleeding and the composite risk score.

The target column is `outcome`. We used stratified folds with seed 701. The overlap count was 20.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.54514 | 0.55956 | 1.404 | 2.681 | 38.50 | 0 | 0 |
| Native stack | 0.60218 | 0.60218 | 2.678 | 2.678 | 15.00 | 0 | 0 |
| Scaled stack | 0.57922 | 0.57682 | 2.699 | 2.682 | 15.33 | 0 | 0 |

### o05 · [Printing-cylinder banding](https://www.openml.org/d/6332)

OpenML · 429 rows · 31 predictors · 2 classes · 173 rows in the smallest class

Predict banding from printing conditions. Retain the earliest documented run per physical cylinder using the recorded date and source row order for same-date ties. Drop the cylinder, customer, job and equipment identifiers, timestamp and constant columns. Use the standard study split because the published OpenML split indexes the unfiltered runs.

The target column is `band_type`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.82560 | 0.84012 | 1.142 | 2.640 | 38.67 | 0 | 0 |
| Native stack | 0.80930 | 0.80930 | 2.643 | 2.643 | 15.00 | 0 | 0 |
| Scaled stack | 0.80302 | 0.77172 | 2.567 | 2.649 | 16.00 | 0 | 0 |

### o06 · [Houston-area eight-hour ozone exceedance](https://www.openml.org/d/1487)

OpenML · 2,534 rows · 72 predictors · 2 classes · 160 rows in the smallest class

Classify measured eight-hour ozone exceedance days in 1998–2004 using the published 72 weather covariates. These consist of wind, temperature, humidity, pressure and precipitation measurements. The published folds mix dates, so this measures classification of held-out days within the collection and does not evaluate future-year forecasting.

The target column is `Class`. We used published folds. The overlap count was 9.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.91313 | 0.92239 | 5.133 | 6.905 | 24.50 | 0 | 0 |
| Native stack | 0.93153 | 0.93153 | 6.855 | 6.855 | 15.00 | 6 | 6 |
| Scaled stack | 0.93755 | 0.93733 | 6.873 | 6.868 | 16.00 | 0 | 0 |

### u08 · [Heart Failure Follow-Up](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records)

UCI · 299 rows · 11 predictors · 2 classes · 96 rows in the smallest class

Clinical follow-up of 299 distinct heart-failure patients in Faisalabad, separate from the Cleveland coronary disease data. Predict observed follow-up death from baseline clinical measurements. Exclude follow-up duration, which is not an intake covariate.

The target column is `DEATH_EVENT`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.71917 | 0.71500 | 0.761 | 0.916 | 19.17 | 0 | 0 |
| Native stack | 0.67917 | 0.67917 | 0.909 | 0.909 | 15.00 | 6 | 6 |
| Scaled stack | 0.71083 | 0.71083 | 0.916 | 0.916 | 15.00 | 0 | 0 |

### u09 · [Chronic Kidney Disease Diagnosis](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)

UCI · 400 rows · 21 predictors · 2 classes · 150 rows in the smallest class

Clinical records from the Apollo Hospital collection in India. Retain the original CKD and non-CKD labels. Drop the row identifier and the renal assays albumin, serum creatinine, and blood urea to reduce direct diagnostic-test leakage. The CSV mirror preserves all 400 released observations and source missing values.

The target column is `classification`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.99956 | 0.99956 | 0.894 | 1.508 | 29.67 | 0 | 0 |
| Native stack | 1.00000 | 1.00000 | 1.502 | 1.502 | 15.00 | 0 | 0 |
| Scaled stack | 1.00000 | 1.00000 | 1.479 | 1.502 | 15.33 | 0 | 0 |

### u10 · [Semiconductor Manufacturing Yield](https://archive.ics.uci.edu/dataset/179/secom)

UCI · 1,567 rows · 96 predictors · 2 classes · 104 rows in the smallest class

SECOM semiconductor manufacturing records with observed individual-product pass or fail labels. Read the corresponding labels file but omit its timestamps. Keep the first 96 sensors in original order to keep dimensionality bounded without outcome-aware selection. The folds compare classification within this released period, rather than future production.

The target column is `result`. We used stratified folds with seed 701. The overlap count was 0.

| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 0.73644 | 0.74053 | 5.513 | 7.832 | 24.00 | 0 | 0 |
| Native stack | 0.58851 | 0.58851 | 7.798 | 7.798 | 15.00 | 6 | 6 |
| Scaled stack | 0.72757 | 0.72757 | 7.826 | 7.826 | 15.00 | 0 | 0 |
