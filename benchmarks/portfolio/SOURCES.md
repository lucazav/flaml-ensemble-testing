# Portfolio development data

The frozen `sources.json` records the candidates, upstream references, exclusions, source hashes and official OpenML splits used by the offline portfolio builder. The five sources per problem type were selected by provenance, suitability and CPU cost before any grid trials. The selected datasets are the five in each group below.

| Binary classification | Multiclass classification | Regression |
| --- | --- | --- |
| Wilt | Yeast | Mercedes-Benz Greener Manufacturing |
| Internet Advertisements | CNAE-9 | Brazilian Houses |
| Satellite | Multiple Features Factors | Communities and Crime |
| Adult | Connect Four | King County House Sales |
| Carvana kick | OkCupid STEM | Boston Housing |

The 75 AMLB tasks outside the two local benchmark panels were screened in task ID order. The audit reserved all 29 local datasets, the 51 TabArena entries and 15 identified variants or related collections. Unknown source collections remain quarantined. In particular, DNA shares its source with TabArena Splice, KC1 belongs to the NASA collection used by PC4 and JM1, and the two MetaQSAR targets come from the same ChEMBL release. The screening uses the official random folds for cross-sectional or fixed-instance tables. The housing and imagery datasets represent particular places and samples, so their results characterize this split protocol.

The existing six TabArena overlap comparisons reproduced byte-for-byte before freezing the manifest. Between each selected source and the 80 local and TabArena datasets, and between selected sources, the new projection check compared row multisets over common predictor names after removing the labels and ignored identifiers. It examined the 34 pairs with two or more shared predictor names. One pair contained every row of the smaller projection. The projection used only age and sex and compared Adult's 1994 census extract to Kaggle's healthcare insurance expenses table. The other pairs shared zero projected rows. Renamed or recoded features require source citations and variant review in addition to the name-based projection check.

```bash
python -m research.automl.overlap --output /tmp/portfolio-overlap.csv
cmp research/automl/overlap.csv /tmp/portfolio-overlap.csv
python -m benchmarks.portfolio_data --audit
```

The audit command checks the manifest and grid digests, the reserved inputs, the selected source metadata and raw data, and the official partitions. It caches downloaded development data outside version control under `.cache/portfolio/openml`.
