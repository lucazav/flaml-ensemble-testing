# Independent validation inputs

All 60 tasks use ten disjoint outer test folds. 25 use published partitions. Other tasks use shuffled folds with seed 701, stratified for classification. The overlap column counts test rows with at least one identical predictor vector on the training side of that split. No rows were removed to improve scores. To avoid unsupported characters in LightGBM, all arms use positional predictor names x0, x1, and so on. The original ordered names are stored in the manifest.

The [frozen manifest](frozen.json) identifies the raw sources, exclusions, targets, hashes and row-level split digests. The [screen](screen.json) covers all 29 earlier test tasks and 15 portfolio development tasks. It compares all predictor distributions up to permutation of rows and columns, ignoring column names. It supplements the reserved identifiers, raw hashes and source review. Re-encoding, partial overlap and hidden source relationships can escape these checks. Interpret scores as random-fold interpolation under each collection's sampling design.

## Binary classification

| Key | Source | Target | Rows | Features | Categorical | Classes | Rows with gaps | Folds | Overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b01 | [ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) | class | 351 | 34 | 0 | 2 | 0 | official | 0.6% |
| b02 | [spambase](https://archive.ics.uci.edu/dataset/94/spambase) | class | 4601 | 57 | 0 | 2 | 0 | official | 11.9% |
| b03 | [haberman](https://archive.ics.uci.edu/dataset/43/haberman+s+survival) | Survival_status | 306 | 3 | 1 | 2 | 0 | official | 12.7% |
| b04 | [congressional-voting](https://archive.ics.uci.edu/dataset/105/congressional+voting+records) | Class | 435 | 16 | 16 | 2 | 203 | official | 28.3% |
| b05 | [cleveland-heart-disease](https://archive.ics.uci.edu/dataset/45/heart+disease) | num | 303 | 12 | 7 | 2 | 2 | official | 0.7% |
| b06 | [hepatitis-prognosis](https://archive.ics.uci.edu/dataset/46/hepatitis) | Class | 155 | 19 | 13 | 2 | 75 | official | 0.0% |
| b07 | [ljubljana-breast-recurrence](https://archive.ics.uci.edu/dataset/14/breast+cancer) | Class | 286 | 9 | 9 | 2 | 9 | official | 12.2% |
| b08 | [spect-heart](https://archive.ics.uci.edu/dataset/95/spect+heart) | OVERALL_DIAGNOSIS | 267 | 22 | 22 | 2 | 0 | shuffled-701 | 24.0% |
| b09 | [irish-school-leaving](https://www.openml.org/d/451) | Leaving_Certificate | 500 | 3 | 1 | 2 | 26 | official | 32.8% |
| b10 | [leptograpsus-crabs](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/crabs.html) | sp | 200 | 6 | 1 | 2 | 0 | shuffled-701 | 0.0% |
| b11 | [analcatdata-lawsuit](https://www.openml.org/d/450) | Laid.off | 264 | 4 | 1 | 2 | 0 | official | 0.8% |
| b12 | [magic-gamma-telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | class: | 19020 | 10 | 0 | 2 | 0 | official | 1.1% |
| b13 | [banknote-authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) | Class | 1372 | 4 | 0 | 2 | 0 | official | 2.4% |
| b14 | [thoracic-surgery](https://archive.ics.uci.edu/dataset/277/thoracic+surgery+data) | Class | 470 | 16 | 13 | 2 | 0 | official | 0.0% |
| b15 | [indian-liver-patient](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) | Class | 583 | 10 | 1 | 2 | 0 | official | 4.1% |
| b16 | [rice-cammeo-osmancik](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) | Class | 3810 | 7 | 0 | 2 | 0 | shuffled-701 | 0.0% |
| b17 | [raisin-varieties](https://archive.ics.uci.edu/dataset/850/raisin) | Class | 900 | 7 | 0 | 2 | 0 | shuffled-701 | 0.0% |
| b18 | [pumpkin-seeds](https://doi.org/10.1007/s10722-021-01226-0) | SeedType | 2500 | 12 | 0 | 2 | 0 | official | 0.0% |
| b19 | [tic-tac-toe](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame) | Class | 958 | 9 | 9 | 2 | 0 | official | 0.0% |
| b20 | [climate-model-crashes](https://archive.ics.uci.edu/dataset/252/climate+model+simulation+crashes) | outcome | 540 | 18 | 0 | 2 | 0 | official | 0.0% |

## Multiclass classification

| Key | Source | Target | Rows | Features | Categorical | Classes | Rows with gaps | Folds | Overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m01 | [Dermatology](https://archive.ics.uci.edu/dataset/33/dermatology) | class | 366 | 34 | 33 | 6 | 8 | official | 0.0% |
| m02 | [Wheat Seeds](https://archive.ics.uci.edu/dataset/236/seeds) | Class | 210 | 7 | 0 | 3 | 0 | official | 0.0% |
| m03 | [Wholesale Customer Region](https://archive.ics.uci.edu/dataset/292/wholesale+customers) | Region | 440 | 7 | 1 | 3 | 0 | official | 0.0% |
| m04 | [Palmer Penguins](https://doi.org/10.1371/journal.pone.0090081) | species | 344 | 5 | 1 | 3 | 11 | official | 0.6% |
| m05 | [Vertebral Column](https://archive.ics.uci.edu/dataset/212/vertebral-column) | class | 310 | 5 | 0 | 3 | 0 | shuffled-701 | 0.0% |
| m06 | [Dry Bean Cultivars](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | Class | 13611 | 16 | 0 | 7 | 0 | shuffled-701 | 0.9% |
| m07 | [Date Fruit Varieties](https://www.muratkoklu.com/datasets/) | Class | 898 | 34 | 0 | 7 | 0 | shuffled-701 | 0.0% |
| m08 | [Egyptian HCV Biopsy Stage](https://archive.ics.uci.edu/dataset/503/hepatitis+c+virus+hcv+for+egyptian+patients) | Baselinehistological staging | 1385 | 15 | 8 | 4 | 0 | shuffled-701 | 0.0% |
| m09 | [Portuguese Secondary-School Grades](https://archive.ics.uci.edu/dataset/320/student) | G3 | 649 | 28 | 26 | 5 | 0 | shuffled-701 | 0.6% |
| m10 | [Cannabis Use Recency](https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified) | Cannabis | 1885 | 12 | 5 | 7 | 0 | shuffled-701 | 0.0% |
| m11 | [Italian Olive Oil Region](https://vincentarelbundock.github.io/Rdatasets/doc/dslabs/olive.html) | region | 572 | 8 | 0 | 3 | 0 | shuffled-701 | 0.0% |
| m12 | [Faculty Rank](https://vincentarelbundock.github.io/Rdatasets/doc/carData/Salaries.html) | rank | 397 | 4 | 2 | 3 | 0 | shuffled-701 | 28.2% |
| m13 | [Bank Job Category](https://vincentarelbundock.github.io/Rdatasets/doc/AER/BankWages.html) | job | 474 | 2 | 1 | 3 | 0 | shuffled-701 | 99.2% |
| m14 | [Australian Intercity Travel Mode](https://vincentarelbundock.github.io/Rdatasets/doc/AER/TravelMode.html) | mode | 210 | 18 | 0 | 4 | 0 | shuffled-701 | 0.0% |
| m15 | [Recreational Fishing Mode](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/fishing.html) | mode | 1182 | 9 | 0 | 4 | 0 | shuffled-701 | 36.1% |
| m16 | [ANES 1996 Party Identification](https://www.statsmodels.org/stable/datasets/generated/anes96.html) | PID | 944 | 5 | 2 | 7 | 0 | shuffled-701 | 0.4% |
| m17 | [Stack Overflow Developer Country](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/stackoverflow.html) | Country | 5594 | 19 | 16 | 5 | 0 | shuffled-701 | 20.9% |
| m18 | [Student Exercise Frequency](https://vincentarelbundock.github.io/Rdatasets/doc/MASS/survey.html) | Exer | 237 | 11 | 6 | 3 | 69 | shuffled-701 | 0.0% |
| m19 | [Lake MacBride Hawks](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/Hawks.html) | Species | 908 | 12 | 2 | 3 | 873 | shuffled-701 | 0.0% |
| m20 | [Cuckoo Egg Host Species](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/Cuckoo.html) | Bird | 120 | 1 | 0 | 6 | 0 | shuffled-701 | 91.7% |

## Regression

| Key | Source | Target | Rows | Features | Categorical | Classes | Rows with gaps | Folds | Overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r01 | [auto-mpg](https://archive.ics.uci.edu/dataset/9/auto+mpg) | class | 398 | 7 | 3 | — | 6 | official | 0.0% |
| r02 | [relative-cpu-performance](https://archive.ics.uci.edu/dataset/29/computer+hardware) | class | 209 | 6 | 0 | — | 0 | official | 14.4% |
| r03 | [fishcatch-weight](https://www.openml.org/d/232) | class | 158 | 7 | 2 | — | 87 | official | 0.0% |
| r04 | [baystate-infant-birthweight](https://www.openml.org/d/203) | class | 189 | 8 | 6 | — | 0 | official | 6.3% |
| r05 | [plasma-retinol](https://www.openml.org/d/511) | RETPLASMA | 315 | 12 | 3 | — | 0 | official | 0.0% |
| r06 | [combined-cycle-power-plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) | PE | 9568 | 4 | 0 | — | 0 | shuffled-701 | 0.8% |
| r07 | [australian-doctor-visits](https://vincentarelbundock.github.io/Rdatasets/doc/AER/DoctorVisits.html) | visits | 5190 | 11 | 6 | — | 0 | shuffled-701 | 40.3% |
| r08 | [cps-1988-wages](https://vincentarelbundock.github.io/Rdatasets/doc/AER/CPS1988.html) | wage | 28155 | 6 | 4 | — | 0 | shuffled-701 | 89.0% |
| r09 | [spanish-household-food-share](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/BudgetFood.html) | wfood | 23972 | 5 | 2 | — | 1 | shuffled-701 | 0.1% |
| r10 | [fair-affair-frequency](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Affairs.html) | affairs | 601 | 8 | 3 | — | 0 | shuffled-701 | 9.0% |
| r11 | [egyptian-skull-breadth](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/skulls.html) | mb | 150 | 4 | 1 | — | 0 | shuffled-701 | 0.0% |
| r12 | [forbes-2000-sales](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/Forbes2000.html) | sales | 2000 | 4 | 2 | — | 0 | shuffled-701 | 0.0% |
| r13 | [anthropometric-body-weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/bdims.html) | wgt | 507 | 24 | 1 | — | 0 | shuffled-701 | 0.0% |
| r14 | [fast-food-sodium](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/fastfood.html) | sodium | 515 | 14 | 1 | — | 214 | shuffled-701 | 2.7% |
| r15 | [high-school-and-beyond-math](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/hsb2.html) | math | 200 | 5 | 5 | — | 0 | shuffled-701 | 84.5% |
| r16 | [first-year-college-gpa](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/satgpa.html) | fy_gpa | 1000 | 4 | 1 | — | 0 | shuffled-701 | 2.6% |
| r17 | [blue-jay-body-mass](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/BlueJays.html) | Mass | 123 | 6 | 1 | — | 0 | shuffled-701 | 0.0% |
| r18 | [african-elephant-shoulder-height](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/ElephantsMF.html) | Height | 288 | 2 | 1 | — | 0 | shuffled-701 | 38.5% |
| r19 | [metropolitan-commute-time](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/MetroCommutes.html) | Time | 2000 | 2 | 1 | — | 0 | shuffled-701 | 97.9% |
| r20 | [domestic-cat-heart-weight](https://vincentarelbundock.github.io/Rdatasets/doc/MASS/cats.html) | Hwt | 144 | 2 | 1 | — | 0 | shuffled-701 | 96.5% |
