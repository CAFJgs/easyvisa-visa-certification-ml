# EasyVisa: Predicting US Visa Certification

**A classification model to triage US labor-certification applications, with an explicit fairness trade-off analysis.**

Logistic Regression · Decision Tree · Random Forest · scikit-learn pipelines · fairness by group · threshold tuning · data-leakage checks

> Academic case study, rebuilt as a portfolio project. Not affiliated with any government agency and not legal advice. See [Disclaimer & attribution](#disclaimer--attribution).

**[Business presentation (PDF, 36 slides)](reports/presentation.pdf)** · [EDA notebook](notebooks/01_eda.ipynb) · [Modeling notebook](notebooks/02_modeling.ipynb)

![Education drives approval](reports/figures/02_education_rate.png)

---

## TL;DR

- **Problem:** a (fictional) consulting firm must help the US Office of Foreign Labor Certification (OFLC) shortlist the employer applications most likely to be certified and explain what drives certification or denial.
- **Data:** 25,480 historical applications, 10 predictors, target 67% Certified / 33% Denied.
- **Model:** Logistic Regression, **test F1 0.817**, with no overfitting (train 0.819). The tuned Random Forest is only +0.004 F1 better but much harder to audit.
- **Key drivers:** education (34% → 87% approval from High School to Doctorate), job experience (+18 pts) and salaried vs. hourly jobs (70% vs. 35%).
- **What makes this analysis different:**
  - a measured **fairness trade-off**: removing the origin variable costs 0.004 F1, but gives identical profiles identical scores;
  - **threshold tuning** selected on training data only, to catch more denials (45% → 55%);
  - a documented **data-leakage check**.
- **Business use:** a triage. About **35% of cases** can be fast-tracked (87% of them are certified); low scorers get an automatic evidence request instead of a costly manual review.

## Business problem

OFLC certifies foreign workers only when employers show there are not enough qualified US workers available at the prevailing wage. Applications grow every year, and reviewing each one by hand is slow. A wrong decision has a cost either way:

| Error | Meaning | Cost |
|---|---|---|
| False positive | Predicted *Certified*, should be *Denied* | A weak case gets through and a qualified US worker may lose the job |
| False negative | Predicted *Denied*, should be *Certified* | A qualified candidate is screened out and a real labor shortage stays unfilled |

Because neither error clearly dominates, the primary metric is **F1**. The recall of **both** classes is also reported, because a high recall on Certified can hide a poor recall on Denied.

## Approach

1. **EDA** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)): univariate, bivariate and multivariate analysis, plus deep dives on origin vs. education, hourly and High School applicants, and company age.
2. **Preprocessing** ([`src/pipeline.py`](src/pipeline.py)): one-hot encoding and scaling inside scikit-learn pipelines, fitted on the training split only.
3. **Modeling** ([`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb)): three classifiers, train vs. test comparison, and tuned trees as a check.
4. **Stress tests:** cost and transparency, fairness by origin, decision threshold, leakage checks.
5. **Recommendations:** triage process, credential verification, policy layer.

## Key findings

| Driver | Certification rate |
|---|---|
| Education | High School 34% · Bachelor's 62% · Master's 79% · Doctorate 87% |
| Job experience | With 75% · Without 56% |
| Unit of wage | Yearly 70% · Hourly 35% |
| US region | Midwest 76% · South 70% · Northeast, West, Island 60–63% |
| Continent of origin | Europe 79% … South America 58% (secondary effect, see below) |
| Wage level, company size and age, full-time, training | Weak or no effect |

![Interactions](reports/figures/04_interactions.png)

**Education drives approval; origin plays a secondary role.**

- The certification rate varies by 53 points across education levels vs. 21 points across continents.
- The association with the outcome (Cramér's V) is 0.33 for education vs. 0.12 for continent.
- Part of Europe's advantage is composition: 23% of European applicants hold a Doctorate, vs. 5% in Asia.
- Degrees are **not standardized across countries**: a 3-year Bologna Bachelor's is not the same as a 4–5-year Latin American *Licenciatura*. Part of the "origin effect" may be credential comparability.

![Origin vs. education](reports/figures/05_origin_vs_education.png)

**Data-quality findings worth knowing:**

- **Hourly wages are not realistic:** the median "hourly" prevailing wage is $373, and weekly and monthly wages are ~$80k per period. The wage *unit* is a useful signal; the wage *amount* outside yearly wages is not.
- **High School applicants look like everyone else** (same wages and full-time share), so the "manual jobs" hypothesis is not supported.
- **Company size does not grow with company age** (r ≈ −0.01), which is unusual for real labour data.

## Model results (test set, n = 7,644)

| Model | Train F1 | Test F1 | Gap | Accuracy | Precision | Recall Certified | Recall Denied |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.819 | **0.817** | 0.001 | 0.737 | 0.762 | 0.881 | 0.448 |
| Decision Tree | 1.000 | 0.745 | 0.255 | 0.660 | 0.747 | 0.744 | 0.493 |
| Random Forest | 1.000 | 0.803 | 0.197 | 0.724 | 0.767 | 0.842 | 0.487 |
| Decision Tree (tuned, depth 5) | 0.825 | 0.818 | 0.007 | 0.728 | 0.739 | 0.918 | 0.347 |
| Random Forest (tuned, depth 10) | 0.831 | 0.821 | 0.010 | 0.743 | 0.767 | 0.884 | 0.460 |
| Logistic Regression, origin-blind | — | 0.813 | — | 0.732 | 0.761 | 0.873 | 0.449 |

![Model comparison](reports/figures/07_model_comparison.png)

## Key decisions and why

**1. Logistic Regression over the tuned Random Forest.**

| | Logistic Regression | Random Forest (tuned) |
|---|---|---|
| Test F1 | 0.817 | 0.821 (+0.004) |
| Training time | Baseline | ~50× slower |
| Scoring time | Baseline | ~10× slower |
| Model size | 22 numbers | ~54,000 tree nodes (4 MB) |
| Explaining one decision | One coefficient per factor | Needs extra tools |

For a public office that must justify each decision, transparency is worth more than +0.004 F1.

**2. Keep or remove origin? An explicit trade-off, not a free win.**

- **Keeping the continent is slightly better overall:** F1 0.817 vs. 0.813; the 95% bootstrap interval of the gain is +0.001 to +0.007.
- **With origin, a European with the same profile scores higher.** Europe is predicted at 92% vs. 79% real, and only 28% of weak European cases are caught.
- **Without origin:** Europe's prediction matches reality, weak European cases caught rise to 55%, and the spread of wrongly approved denials across continents shrinks from 29 to 14 points. The cost is that South America drops from 58% to 44% of denials caught.
- **Recommendation:** deploy origin-blind. Identical profiles get identical scores, and labor certification does not assess nationality. The cost is stated and should be monitored.

![Fairness by origin](reports/figures/09_fairness_origin.png)

**3. The decision threshold is a policy choice.** It is selected on out-of-fold predictions of the **training** set, so the test set is not used to pick it:

| Threshold | F1 | Precision | Denials caught |
|---|---|---|---|
| 0.50 | 0.815 | 0.764 | 46% |
| 0.60 | 0.804 | 0.787 | 55% |

At 0.60 the model catches 55% of denials instead of 46%, for −0.011 F1. Which threshold to use depends on how much OFLC wants to protect US workers vs. speed up approvals.

![Threshold trade-off](reports/figures/10_threshold_tradeoff.png)

**4. Leakage checks.**

- Encoding, scaling, tuning and threshold selection are fitted on the training data only.
- There are 0 identical rows between train and test, and no feature is derived from the outcome.
- Cross-validated F1 (0.818) matches the test F1 (0.817).

## Recommendations

1. **Use the model as decision support, not as the decision-maker.** Officers keep the final word, especially on denials.
2. **Two-speed triage:**
   - score ≥ 0.80: fast-track (35% of cases, 87% certified);
   - 0.40–0.80: standard review;
   - < 0.40: automatic evidence request (14% of cases, 68% denied). A human looks again only for shortage occupations, as DOL's Schedule A already does for nurses and physical therapists.
3. **Verify credentials, not labels.** 78% of false positives are Bachelor's and/or have no experience. Capture years of study, institution and an accredited equivalency.
4. **Policy and compliance layer.** Apply current government directives as explicit, documented rules **outside** the model, so they can be switched on or off and audited, instead of being learned silently from data.
5. **Retrain each fiscal year** and monitor F1, both recalls and fairness by origin.

## Limitations and open hypotheses

The dataset has no occupation, industry, nationality, credential details or decision dates. These hypotheses remain open:

| Hypothesis | What this data shows | Data needed |
|---|---|---|
| Europe's advantage reflects credential quality or job type | ~10 pts above its expected rate | Years of study, field, institution, equivalency |
| Hourly jobs are trade or manual work | Hourly applicants have less experience and more come from the Americas | Occupation (SOC) code, industry |
| Younger firms hire more abroad | 54% of filings come from firms founded 1991–2016 | Industry, filings per employer |
| Policy shifts change approval rates | Only one period is available | Decision dates across fiscal years |

## Repository structure

```
easyvisa-visa-certification-ml/
├── README.md
├── data/README.md            # data dictionary and how to obtain the file (CSV not included)
├── notebooks/
│   ├── 01_eda.ipynb          # exploratory analysis and deep dives
│   └── 02_modeling.ipynb     # models, fairness, threshold, leakage checks
├── src/pipeline.py           # leak-proof scikit-learn pipeline (CLI)
├── reports/
│   ├── presentation.pdf      # business presentation (36 slides)
│   ├── metrics.json          # output of src/pipeline.py
│   └── figures/              # charts used in this README
├── requirements.txt
└── LICENSE
```

## How to run

```bash
git clone https://github.com/CAFJgs/easyvisa-visa-certification-ml.git
cd easyvisa-visa-certification-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# place the dataset at data/EasyVisa.csv (see data/README.md), then:
python src/pipeline.py --data data/EasyVisa.csv     # prints metrics, writes reports/metrics.json
jupyter notebook notebooks/                          # run 01_eda, then 02_modeling
```

All random processes use `random_state=1`, so results are reproducible.

## Disclaimer & attribution

- **Academic case study.** This project was completed in 2026 as part of the Great Learning AI & Data Science program, where it received full marks. The business scenario and the dataset were provided by the program. This repository is my own re-implementation for portfolio purposes:
  - the problem statement is written in my own words;
  - the code, notebooks and presentation were rebuilt;
  - no course templates, solution notebooks, slides or logos are redistributed.
- **Dataset not included.** The data was provided for educational use and is not redistributed here (see [`data/README.md`](data/README.md)). It is not official OFLC data, and results do not describe real US immigration outcomes.
- **No affiliation.** *EasyVisa* is a fictional company. This work is not affiliated with, endorsed by or representative of OFLC, the US Department of Labor, USCIS, any government agency or Great Learning.
- **Not legal or immigration advice.** The model is an educational prototype and must not be used to make real visa decisions.
- **Origin ≠ race or nationality.** `continent` is a coarse variable; findings about it describe this dataset only.
- **Policy and legal references** reflect public sources as of 2026 and may change.
- **Tools.** Parts of the code and text were drafted with the help of an AI assistant. I reviewed, ran and validated all analyses and results.

## References

- 20 CFR 656.5, Schedule A shortage occupations: <https://www.law.cornell.edu/cfr/text/20/656.5>
- PERM labor certification and EB-2 / EB-3 categories: <https://www.lighthousehq.com/blog/labor-certification-perm-for-eb-2-and-eb-3-green-cards>
- Foreign degree equivalency (3-year degrees): <https://www.rnlawgroup.com/eb-2-vs-eb-3-understanding-foreign-degree-equivalencies-for-u-s-immigration/>
- Congressional Research Service, *Permanent Employment-Based Immigration and the Per-country Ceiling* (R45447): <https://www.everycrsreport.com/reports/R45447.html>
- Oreopoulos, P. (2011). Why Do Skilled Immigrants Struggle in the Labor Market? A Field Experiment with Thirteen Thousand Resumes. *American Economic Journal: Economic Policy*, 3(4). <https://www.nber.org/papers/w15036>

## Author

**Jimena Campos** · AI & Data Science program, 2026 · [LinkedIn](https://www.linkedin.com/in/jimena-camposf17/)

Code is released under the MIT License (see [`LICENSE`](LICENSE)). The license covers the code in this repository only, not the dataset or the original course materials.
