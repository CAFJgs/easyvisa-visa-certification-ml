# Data

The dataset is **not included** in this repository. It was provided for educational use within an AI & Data Science program, and its redistribution terms are not documented, so it is not republished here.

To run the notebooks and `src/pipeline.py`, place your copy of the file at:

```
data/EasyVisa.csv
```

`.gitignore` excludes CSV files in this folder so the data is never committed by accident.

## Description

- 25,480 rows (one per visa application) and 12 columns
- Target: `case_status` (Certified 66.8% / Denied 33.2%)
- Not official OFLC data. The records do not describe real US immigration outcomes.

| Column | Description | Type |
|---|---|---|
| `case_id` | ID of each application (dropped before modeling) | ID |
| `continent` | Continent of the employee (a coarse variable, not race or nationality) | Categorical (6) |
| `education_of_employee` | High School, Bachelor's, Master's, Doctorate | Categorical (4) |
| `has_job_experience` | Employee has job experience (Y/N) | Binary |
| `requires_job_training` | Employee requires job training (Y/N) | Binary |
| `no_of_employees` | Number of employees of the employer | Numeric |
| `yr_of_estab` | Year the employer was established | Numeric |
| `region_of_employment` | Intended US region of employment | Categorical (5) |
| `prevailing_wage` | Average wage paid to similar workers in the area | Numeric |
| `unit_of_wage` | Hour, Week, Month or Year | Categorical (4) |
| `full_time_position` | Full-time (Y) or part-time (N) | Binary |
| `case_status` | Certified or Denied (target) | Target |

## Known data-quality notes

- **Negative employee counts:** 33 rows. They are treated as sign typos (absolute value).
- **Wage amounts by unit are not realistic:** the median hourly wage is $373 and weekly/monthly wages are ~$80k per period. Use the wage *unit* as a signal, not the amount.
- **Weak relationships between variables:** company size does not grow with company age, and Doctorates have the lowest median yearly wage. The data may be anonymized or partly simulated, so conclusions describe this dataset only.
