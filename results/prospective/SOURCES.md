# The 50 independent prediction problems

This register identifies the source of each table, the target to predict, the number of usable records and the number of input columns. Each source link points to a description or catalog page. The raw download links and preparation rules below identify the actual data used. Some UCI files come from public mirrors. The [machine-readable manifest](frozen.json) also records checksums, retained column names and the ten partition hashes for each problem.

The panel draws from OpenML and other public sources (14), Rdatasets (27), UCI (9). We compared input distributions against 149 earlier datasets after removing column names and ignoring row and column order. We also checked identifiers, names, source families and available byte hashes. A re-encoded table or shared subset of records can escape these checks.

Overlap is the percentage of records with an identical input vector in the corresponding training partition, measured over all ten test folds. The benchmark scores folds 0 and 5. The results describe prediction for held-out rows. They do not measure future performance after a change of time, site, population or data collection method.

## Multiclass classification

| Key | Source | Target | Rows | Inputs | Classes | Overlap |
| --- | --- | --- | --- | --- | --- | --- |
| po01 | [AVONET bird foraging lifestyle](https://doi.org/10.1111/ele.13898) | Primary.Lifestyle | 2083 | 11 | 5 | 0.0% |
| po02 | [Brazil tourism trip frequency](https://www.openml.org/d/186) | Trips | 367 | 4 | 3 | 9.0% |
| po03 | [Fashion-MNIST 100-pixel subset](https://www.openml.org/d/44698) | class | 2000 | 100 | 10 | 0.0% |
| po04 | [Soccer player position](https://www.openml.org/d/46764) | class | 3611 | 11 | 4 | 0.0% |
| po05 | [Brazilian skin lesion diagnosis](https://www.openml.org/d/46630) | diagnostic | 1373 | 21 | 6 | 9.7% |
| po06 | [Regensburg pediatric appendicitis management](https://www.openml.org/d/46981) | Management | 780 | 48 | 3 | 0.0% |
| po07 | [SUPPORT hospital admission diagnosis group](https://www.openml.org/d/46860) | dzgroup | 9105 | 16 | 8 | 0.0% |
| pr01 | [Kakadu Conservation Bid Responses](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Kakadu.html) | answer | 1827 | 19 | 3 | 0.2% |
| pr02 | [Displaced Workers’ Reported Job Loss Reason](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Benefits.html) | joblost | 4877 | 12 | 4 | 0.2% |
| pr03 | [British Survey Rating of Immigration’s Economic Effect](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/ESS9GB.html) | imbgeco | 1887 | 7 | 11 | 0.1% |
| pr04 | [OASIS Cross-Sectional Dementia Rating](https://vincentarelbundock.github.io/Rdatasets/doc/NeuroDataSets/OASIS_cross_tbl_df.html) | CDR | 233 | 6 | 3 | 0.0% |
| pr05 | [Boston HELP Trial Primary Substance](https://vincentarelbundock.github.io/Rdatasets/doc/mosaicData/HELPrct.html) | substance | 453 | 14 | 3 | 0.0% |
| pr06 | [Coffee Quality Institute Recorded Cultivar](https://vincentarelbundock.github.io/Rdatasets/doc/bayesrules/coffee_ratings.html) | variety | 467 | 21 | 8 | 0.0% |
| pr07 | [September 2017 Pulse Survey Party Affiliation](https://vincentarelbundock.github.io/Rdatasets/doc/bayesrules/pulse_of_the_nation.html) | party | 1000 | 13 | 3 | 0.0% |
| pr08 | [Liberal Arts College Mathematics Course Taken](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/MathPlacement.html) | Course | 2676 | 7 | 8 | 0.7% |
| pr09 | [Thoracic Surgery Trial Immediate Cough Severity](https://vincentarelbundock.github.io/Rdatasets/doc/medicaldata/licorice_gargle.html) | extubation_cough | 233 | 9 | 3 | 0.0% |
| pr10 | [Online Personality Inventory Education Level](https://vincentarelbundock.github.io/Rdatasets/doc/heplots/TIPI.html) | education | 1768 | 15 | 4 | 0.0% |
| pr11 | [Cardiovascular MRI Cohort General Health Rating](https://vincentarelbundock.github.io/Rdatasets/doc/CardioDataSets/mriCardioVars_tbl_df.html) | genhlth | 721 | 25 | 4 | 0.0% |
| pr12 | [UK Household Survey Highest Qualification](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/smoking.html) | highest_qualification | 1691 | 10 | 8 | 5.3% |
| pr24 | [Chicago Rental Listing Type](https://vincentarelbundock.github.io/Rdatasets/doc/bayesrules/airbnb.html) | room_type | 1561 | 11 | 3 | 1.0% |
| pr25 | [Australian Weather Station](https://vincentarelbundock.github.io/Rdatasets/doc/bayesrules/weather_australia.html) | location | 300 | 17 | 3 | 0.0% |
| pr26 | [US Congressional Position on Anti-Piracy Bills](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/piracy.html) | stance | 229 | 6 | 3 | 0.0% |
| pu06 | [German HCV Donor and Patient Stage](https://archive.ics.uci.edu/dataset/571/hcv+data) | Category | 608 | 12 | 4 | 0.0% |
| pu07 | [Indoor Wi-Fi Room Localization](https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization) | room | 2000 | 7 | 4 | 0.0% |


## Binary classification

| Key | Source | Target | Rows | Inputs | Classes | Overlap |
| --- | --- | --- | --- | --- | --- | --- |
| po08 | [Caracas cervical biopsy result](https://github.com/datasets/cervical-cancer) | Biopsy | 858 | 28 | 2 | 5.5% |
| po09 | [Jain University campus placement](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement) | status | 215 | 11 | 2 | 0.0% |
| po10 | [Online dress recommendation](https://www.openml.org/d/23381) | Class | 500 | 11 | 2 | 0.8% |
| po11 | [TCGA glioma histological grade](https://www.openml.org/d/46846) | Grade | 839 | 20 | 2 | 0.5% |
| po12 | [Home equity loan default](https://www.openml.org/d/46431) | bad | 5960 | 20 | 2 | 0.0% |
| po13 | [Pistachio cultivar shape](https://citedata.com/DataSet/Detail/6) | Class | 1718 | 16 | 2 | 0.0% |
| po14 | [Biomedical carrier status](https://www.openml.org/d/481) | class | 209 | 5 | 2 | 0.0% |
| pr13 | [1981 Swiss Labor Force Participation](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SwissLabor.html) | participation | 872 | 6 | 2 | 0.0% |
| pr14 | [Portuguese Hotels First-Time Guest Cancellation](https://vincentarelbundock.github.io/Rdatasets/doc/bayesrules/hotel_bookings.html) | is_canceled | 968 | 13 | 2 | 5.9% |
| pr15 | [Transitional Justice Museum Follow-Up Participation](https://vincentarelbundock.github.io/Rdatasets/doc/experimentr/balcells.html) | f3 | 264 | 13 | 2 | 0.0% |
| pr16 | [Scottish Health Survey Cardiovascular Diagnosis](https://vincentarelbundock.github.io/Rdatasets/doc/CardioDataSets/scottish_CVD_df.html) | cvddef | 8804 | 5 | 2 | 3.3% |
| pr27 | [UK Lung Nodule Malignancy](https://vincentarelbundock.github.io/Rdatasets/doc/OncoDataSets/LungNodulesDetected_df.html) | malignant | 999 | 7 | 2 | 0.4% |
| pu08 | [ACTG 175 Recorded Trial Endpoint](https://archive.ics.uci.edu/dataset/890/aids+clinical+trials+group+study+175) | infected | 2139 | 18 | 2 | 0.0% |
| pu09 | [Debrecen Messidor Retinal Grading](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) | Class | 1151 | 17 | 2 | 0.9% |


## Regression

| Key | Source | Target | Rows | Inputs | Classes | Overlap |
| --- | --- | --- | --- | --- | --- | --- |
| pr17 | [1987 Windsor House Sale Price](https://vincentarelbundock.github.io/Rdatasets/doc/AER/HousePrices.html) | price | 546 | 11 | — | 5.7% |
| pr18 | [California District Fifth-Grade Mathematics Score](https://vincentarelbundock.github.io/Rdatasets/doc/AER/CASchools.html) | math | 420 | 9 | — | 0.0% |
| pr19 | [2005 GM Used-Car Suggested Retail Price](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/car_prices.html) | Price | 804 | 17 | — | 0.2% |
| pr20 | [2012 American Community Survey Personal Income](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/acs12.html) | income | 1623 | 12 | — | 4.8% |
| pr21 | [Dutch Menswear Store Sales per Square Meter](https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Clothing.html) | sales | 400 | 10 | — | 0.5% |
| pr22 | [Solid Biomass Higher Heating Value](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/biomass.html) | HHV | 500 | 5 | — | 0.0% |
| pr23 | [1991 SIPP Family Net Financial Assets](https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/k401ksubs.html) | nettfa | 9275 | 6 | — | 0.2% |
| pu01 | [1985 Ward’s Automobile Price](https://archive.ics.uci.edu/dataset/10/automobile) | price | 201 | 23 | — | 8.0% |
| pu02 | [Montesinho Forest Fire Burned Area](https://archive.ics.uci.edu/dataset/162/forest+fires) | area | 517 | 12 | — | 4.4% |
| pu03 | [BUPA Blood Tests and Reported Alcohol Intake](https://archive.ics.uci.edu/dataset/60/liver+disorders) | drinks | 345 | 5 | — | 2.3% |
| pu04 | [Daphnia Acute Aquatic Toxicity](https://archive.ics.uci.edu/dataset/505/qsar+aquatic+toxicity) | LC50 | 546 | 8 | — | 2.6% |
| pu05 | [New Taipei Property Transaction Price](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set) | Y house price of unit area | 414 | 6 | — | 8.7% |


## Preparation by dataset

### po01 · AVONET bird foraging lifestyle

Predict the recorded primary lifestyle from measured morphology. Keep only species without trait inference and select the first species by scientific name in each genus. Exclude taxonomy, ecological annotations, geography, sample counts and specimen provenance. [Data file](https://raw.githubusercontent.com/stephchia/bird-morphology-tda/757d16598fa00ce0e5696a22a54807ad2d299e01/data/raw/AVONET_birdtree.csv)

### po02 · Brazil tourism trip frequency

Predict whether the survey respondent reported zero, one or multiple trips. Use age, sex, income and road access. Keep respondents with recorded age and income. Remove travel cost and activity fields whose timing is unclear and remove the duplicate income transformation. [Data file](https://openml.org/data/v1/download/3623/braziltourism.arff)

### po03 · Fashion-MNIST 100-pixel subset

Classify garment type from the published OpenML seed-zero sample of 2,000 Zalando article images and 100 pixel columns. [Data file](https://openml.org/data/v1/download/22111460/Fashion-MNIST_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True.arff)

### po04 · Soccer player position

Classify soccer playing position from player attributes and per-match season statistics. The table contains one record per player and provides no names or team identifiers. [Data file](https://openml.org/data/v1/download/22121480/football-player-position.arff)

### po05 · Brazilian skin lesion diagnosis

Classify clinical skin lesion type from patient and lesion characteristics. Retain the first image identifier for each patient, then remove patient, lesion and image identifiers and biopsy status. [Data file](https://openml.org/data/v1/download/22121323/Skin_Cancer_PAD-UFES-20.arff)

### po06 · Regensburg pediatric appendicitis management

Classify conservative, primary surgical or secondary surgical management from the initial patient and ultrasound assessment. Exclude other outcomes, hospital stay, procedure status and potentially downstream perforation and abscess fields. [Data file](https://openml.org/data/v1/download/22125398/regensburg_pediatric_appendicitis.arff)

### po07 · SUPPORT hospital admission diagnosis group

Classify the recorded admission disease group for seriously ill adults from age, sex and physiologic measurements. Remove the higher-level diagnosis class, comorbid diagnosis flags, prognostic scores, subsequent mortality, hospital use and follow-up fields. [Data file](https://openml.org/data/v1/download/22124423/Support2.arff)

### po08 · Caracas cervical biopsy result

Predict the recorded biopsy result from pre-screening demographics and risk history. Exclude disease diagnosis flags and the three other screening-test outcomes. [Data file](https://raw.githubusercontent.com/datasets/cervical-cancer/aa9a08f4f38cfcff73b91b500f76a9c5fb28c368/data/cervical-cancer.csv)

### po09 · Jain University campus placement

Predict the placement outcome from academic records and work experience. Remove the student row number, gender and salary offered after placement. [Data file](https://raw.githubusercontent.com/dharsandip/Campus-Recruitment-Dataset/b4347d5fa9ef26316f2c22da5c70e72824a3ede9/Placement_Data_Full_Class.csv)

### po10 · Online dress recommendation

Predict the released recommendation label using product attributes. The OpenML version has already removed the dress ID and the sales history. Remove customer rating as an additional possible recommendation proxy. [Data file](https://openml.org/data/v1/download/1910507/dresses-sales.arff)

### po11 · TCGA glioma histological grade

Classify the recorded historical LGG or GBM grade using clinical and molecular measurements. Exclude race and the IDH mutation fields, which are used in modern diagnostic definitions. [Data file](https://openml.org/data/v1/download/22124409/glioma_grading_clinical_and_mutation_features.arff)

### po12 · Home equity loan default

Predict later loan delinquency or default from recorded loan and credit characteristics. The published table contains no customer identifiers. [Data file](https://openml.org/data/v1/download/22121041/HMEQ_Data.arff)

### po13 · Pistachio cultivar shape

Classify Siirt and Kirmizi cultivars from 16 measured shape descriptors. Use the published 1,718-row labeled modeling subset of the 2,148-image collection. [Data file](https://raw.githubusercontent.com/harish-wolf/Pistachio-Seed-Quality-Classification/eeffc9152af8a34b144a47c9c151af9ef2459cea/pistachio.csv)

### po14 · Biomedical carrier status

Classify carrier status from age and the four recorded blood measurements. Remove the observation number, blood-sample identifier and collection date. [Data file](https://openml.org/data/v1/download/52593/biomed.arff)

### pr01 · Kakadu Conservation Bid Responses

Predict the three recorded response patterns to paired conservation bids from the original respondent survey. Exclude willingness-to-pay bounds computed from those responses. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Ecdat/Kakadu.csv)

### pr02 · Displaced Workers’ Reported Job Loss Reason

Predict the recorded reason for job displacement from worker characteristics and regional labor conditions. Exclude geographic codes, displacement year, the constant blue-collar indicator and the unemployment insurance outcome and replacement rate. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Ecdat/Benefits.csv)

### pr03 · British Survey Rating of Immigration’s Economic Effect

Predict one of eleven original response ratings from demographics and political self-placement. Exclude respondent identifiers, interview dates, constant survey fields, other immigration items and the scale that includes the target. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/stevedata/ESS9GB.csv)

### pr04 · OASIS Cross-Sectional Dementia Rating

Classify clinical dementia ratings 0, 0.5 and 1 from demographics and MRI measurements. Keep the three original ratings with at least 15 participants. All retained rows are distinct participants from the initial scan series. Exclude the subject ID, cognitive screening score, inter-scan delay, constant handedness and the atlas scaling factor. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/NeuroDataSets/OASIS_cross_tbl_df.csv)

### pr05 · Boston HELP Trial Primary Substance

Classify the primary substance recorded at intake for participants in the Health Evaluation and Linkage to Primary Care trial. Use baseline demographic and health information. Exclude direct consumption fields, redundant fields, the subject identifier, treatment assignment and subsequent outcomes. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/mosaicData/HELPrct.csv)

### pr06 · Coffee Quality Institute Recorded Cultivar

Predict recorded cultivar from batch characteristics and cupping measurements. Keep the first batch per named farm and country, and retain eight recorded categories with at least 15 farms. Exclude producer identifiers and the total cupping score derived from the component ratings. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/bayesrules/coffee_ratings.csv)

### pr07 · September 2017 Pulse Survey Party Affiliation

Classify the three recorded party affiliations in the September 2017 U.S. survey using demographic and opinion responses. Exclude approval of the sitting president to keep the task focused on the remaining questions. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/bayesrules/pulse_of_the_nation.csv)

### pr08 · Liberal Arts College Mathematics Course Taken

Predict the mathematics course actually taken from earlier school results and admissions test scores. Keep the first source record per student and retain eight well-represented course codes. Exclude the placement score and recommendation, enrollment decisions derived from the recommendation and subsequent grades. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Stat2Data/MathPlacement.csv)

### pr09 · Thoracic Surgery Trial Immediate Cough Severity

Classify the three recorded cough severity levels immediately after extubation. Use demographics, preoperative observations, assigned treatment and surgery size. Exclude postoperative outcomes measured later. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/medicaldata/licorice_gargle.csv)

### pr10 · Online Personality Inventory Education Level

Classify educational attainment using personality scores and other respondent information from the public Ten Item Personality Inventory extract. Each retained row is a completed response with a recorded education level. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/heplots/TIPI.csv)

### pr11 · Cardiovascular MRI Cohort General Health Rating

Predict the four recorded general-health categories with at least 15 participants, using clinical and MRI measurements. Each row represents one participant. Exclude the patient identifier, imaging date and mortality follow-up fields. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/CardioDataSets/mriCardioVars_tbl_df.csv)

### pr12 · UK Household Survey Highest Qualification

Predict the eight recorded educational qualifications from demographics and survey responses. Exclude the tobacco-type item. This is a UK household survey extract from stats4schools. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/openintro/smoking.csv)

### pr13 · 1981 Swiss Labor Force Participation

Predict reported labor force participation from individual and household characteristics in the 1981 Swiss SOMIPOPS cross-section. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/SwissLabor.csv)

### pr14 · Portuguese Hotels First-Time Guest Cancellation

Predict cancellation of bookings recorded for first-time guests in a random sample from two Portuguese hotels. Use booking details and exclude calendar dates, business identifiers, repeat-guest histories, room assignments and fields updated during or after the reservation. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/bayesrules/hotel_bookings.csv)

### pr15 · Transitional Justice Museum Follow-Up Participation

Predict whether a field-experiment participant completed the follow-up questionnaire, using recorded pretreatment characteristics and assignment. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/experimentr/balcells.csv)

### pr16 · Scottish Health Survey Cardiovascular Diagnosis

Predict the recorded doctor-diagnosed cardiovascular-disease indicator from respondent characteristics, smoking and a neighborhood deprivation score. Exclude respondent and area identifiers. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/CardioDataSets/scottish_CVD_df.csv)

### pr17 · 1987 Windsor House Sale Price

Predict observed sale prices from property characteristics for houses sold in Windsor, Ontario, between July and September 1987. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/HousePrices.csv)

### pr18 · California District Fifth-Grade Mathematics Score

Predict district-level fifth-grade mathematics performance from school resources and district demographics. Exclude school and geographic identifiers and the reading result from the same assessment. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/CASchools.csv)

### pr19 · 2005 GM Used-Car Suggested Retail Price

Predict Kelley Blue Book suggested retail valuations from recorded mileage and specifications for 2005 GM vehicles. The outcome is a price-guide valuation. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/modeldata/car_prices.csv)

### pr20 · 2012 American Community Survey Personal Income

Predict reported annual personal income among respondents with a recorded income, using employment and demographic information in the 2012 American Community Survey extract. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/openintro/acs12.csv)

### pr21 · Dutch Menswear Store Sales per Square Meter

Predict annual sales per square meter from staffing, investments and store characteristics in the 1990 cross-section. Exclude total sales, which defines the target together with floor space, and the reported gross profit margin. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/Ecdat/Clothing.csv)

### pr22 · Solid Biomass Higher Heating Value

Predict the measured higher heating value of solid biomass fuel using five elemental measurements. Keep the first measurement per named sample and exclude the sample identifier and the original train/test flag. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/modeldata/biomass.csv)

### pr23 · 1991 SIPP Family Net Financial Assets

Predict family net financial assets in the 1991 Survey of Income and Program Participation using income, household characteristics and employer plan eligibility. Exclude retirement-account ownership and redundant squared columns. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/wooldridge/k401ksubs.csv)

### pr24 · Chicago Rental Listing Type

Classify a Chicago rental listing from its published price, accommodation, location and review attributes. This is a snapshot of 2016 listings. Several listings may share a host. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/bayesrules/airbnb.csv)

### pr25 · Australian Weather Station

Identify which of three Australian stations recorded the daily measurements. Keep the month for seasonal context. Exclude the year, day number and prospective rain fields. This is a station identification task, with no attempt to predict future weather. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/bayesrules/weather_australia.csv)

### pr26 · US Congressional Position on Anti-Piracy Bills

Classify stated positions on the 2011 PIPA and SOPA bills from political affiliation, service, state, chamber and earlier campaign contributions. Remove names and omit 294 members whose stance is unknown and 11 undecided members. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/openintro/piracy.csv)

### pr27 · UK Lung Nodule Malignancy

Estimate malignancy in the sample of small lung nodules from three UK academic centers using the recorded patient and scan characteristics. The table lacks patient identifiers, so record-level splitting cannot ensure separation by patient. [Data file](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/OncoDataSets/LungNodulesDetected_df.csv)

### pu01 · 1985 Ward’s Automobile Price

One vehicle configuration from the 1985 Ward’s Automotive Yearbook and associated industry sources per row. Predict listed price from vehicle specifications. Omit the insurance risk score, which incorporates price, the insurance loss measure, and four records with an unknown price. [Data file](https://raw.githubusercontent.com/JosueAfouda/Prix-Voiture/c90f840c344f9b24298d0d77facd1463d0290838/imports-85.data)

### pu02 · Montesinho Forest Fire Burned Area

Recorded fire occurrences in Montesinho Natural Park, Portugal. Predict burned hectares on the original scale from weather, fire weather indices, season and map cells. The folds measure interpolation among records from this park. [Data file](https://raw.githubusercontent.com/jpdol/ForestFires/3d9f6b41a95b4a28d3db23571396e3ee45d6df39/forestfires.csv)

### pu03 · BUPA Blood Tests and Reported Alcohol Intake

The BUPA Medical Research study gives one row per male participant. Predict reported daily alcohol intake from five blood tests. The documented analysis partition selector is excluded. [Data file](https://raw.githubusercontent.com/Nezar01/liver-disorders-ML/ce790a9f1ae1b10a5252fa5045d974e8b0eb43b6/bupa.data)

### pu04 · Daphnia Acute Aquatic Toxicity

Cassotti and colleagues’ Daphnia magna aquatic toxicity data. Predict the published quantitative 48-hour endpoint from eight molecular descriptors for each compound. [Data file](https://raw.githubusercontent.com/chilaact/predict_aquatic_toxity/7b4c73ac98450c24545656a5791af91d7eaf079f/qsar_aquatic_toxicity.csv)

### pu05 · New Taipei Property Transaction Price

I-Cheng Yeh’s transactions in the Xindian district of New Taipei City. Predict price per unit area conditional on the known transaction period, house age and location. The mirror omits the original row number. Random folds estimate interpolation during the observed period. [Data file](https://raw.githubusercontent.com/OLAMIDE100/House_Price_Prediction/6c565c19fc820c409d82203c174b8192baa6e76e/Real%20estate%20valuation%20data%20set.xlsx)

### pu06 · German HCV Donor and Patient Stage

Diagnostic measurements from German blood donors and patients with hepatitis C. Retain the four recorded donor, hepatitis, fibrosis and cirrhosis categories. The seven suspected donor records provide insufficient class support. Remove the row number. [Data file](https://raw.githubusercontent.com/Fredase/HCVDATA/94395bbfa55921f57638232190cd67b2fbe36daa/hcvdat0.csv)

### pu07 · Indoor Wi-Fi Room Localization

Measured signal strengths for seven access points visible to a smartphone. Predict one of four rooms in the recorded building. The source supplies room labels and signal strengths. The comparison measures localization within that building. [Data file](https://raw.githubusercontent.com/joachimvalente/decision-tree-cart/fa6eb90a0746e59c730209f73a6237cc4326da96/wifi_localization.txt)

### pu08 · ACTG 175 Recorded Trial Endpoint

One participant per record in the ACTG 175 randomized treatment trial. The mirror labels the recorded failure or censoring indicator as infected and omits the patient number. Predict recorded trial failure from baseline patient data and treatment assignment. Remove follow-up time, treatment discontinuation, and post-baseline CD4 and CD8 counts. [Data file](https://raw.githubusercontent.com/sayande01/AIDS_INFECTION_PREDICTION_MACHINE_LEARNING/67624903d66f3f3e5cd7eacfb71224427396afa7/AIDS_Classification.csv)

### pu09 · Debrecen Messidor Retinal Grading

Antal and Hajdu’s image-derived Messidor table. Predict the reference retinopathy grade as recorded in the source. Omit the binary abnormality pre-screen and AM/FM classifier output, keeping image quality, lesion counts and anatomical descriptors. Patient and hospital identifiers are unavailable in the tabular source. [Data file](https://raw.githubusercontent.com/DavidRady/ML-Classification/fadbef114f92753425b8526217555346c692f008/data/messidor_features.arff)
