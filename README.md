# OutageCast: next-day power outage forecasts for U.S. counties

OutageCast predicts, at 18:00 local time the evening before, whether a U.S. county will have a major power outage the next day. A major outage means at least 5% of the county's customers are out for at least one hour. The inputs are DOE EAGLE-I outage history, National Weather Service watches, warnings and advisories, day 2 storm and rain outlooks, and static county data. The project includes a graph model (HG-STGN), baselines to compare it with, a Slurm pipeline for NCSA Delta, and a D3 map that shows each forecast next to what happened.

## Course and team

Final project for DS 340W (Applied Data Sciences) at Penn State, fall 2026, Team 15. The team had one member, Neel Modi. Parts of the code were built with Claude Code.

## Methods

- Data: EAGLE-I outage records joined with NWS products by the time they were first issued, for 2,951 counties and 3,278 days. Every input is cut off at the 18:00 issue time.
- Split: trained on 2017 to 2021, tuned on 2022 to 2023, and tested once on 2024 to 2025.
- HG-STGN: a graph network that reads 14 days of history, shares information between neighboring counties, and weights its expert heads by the forecast hazard.
- Comparisons: persistence, climatology, a 30-day average, logistic regression, a decision tree, random forest, LightGBM, XGBoost, CatBoost, MLP, TabM, GRU, GraphSAGE and GAT.

## Results

Test years 2024 to 2025, where 1.74% of county-days had a major outage. The main metric is the area under the precision-recall curve (PR-AUC), with 95% intervals from the final report.

| Model | PR-AUC |
|---|---|
| Persistence | 0.092 [0.075, 0.114] |
| Logistic regression | 0.174 [0.153, 0.197] |
| Random forest | 0.193 [0.170, 0.219] |
| LightGBM | 0.237 [0.210, 0.265] |
| HG-STGN | 0.238 [0.210, 0.267] |
| HG-STGN + LightGBM ensemble | 0.247 [0.219, 0.276] |

HG-STGN is level with LightGBM, so the results don't show that the graph model beats the boosted tree. Averaging the two gave the best score. Removing the day-ahead hazard inputs cost the most skill, and the hazard gate added almost nothing. Most major outages happened on days with no warning.

![OutageCast map for September 27, 2024](figures/fig_demo_map.jpg)

## Repo layout

| Folder | Contents |
|---|---|
| `code/acquire`, `code/quality`, `code/s03`, `code/target` | Download, data quality checks and target analysis |
| `code/v2` | Feature pipeline, models, experiments, tests and report scripts |
| `code/slurm`, `code/tools` | Batch jobs and helper scripts for NCSA Delta |
| `demo` | The OutageCast web page (D3) and the script that builds its data files |
| `figures` | Result figures and two screenshots of the demo |

Account names and user IDs in the cluster paths were replaced with `YOUR_ACCOUNT` and `<user>`. Some code comments mention planning documents that aren't in this repo.

## Data

No data is included. The EAGLE-I county outage data from the U.S. Department of Energy and Oak Ridge National Laboratory is public (CC BY 4.0): https://doi.org/10.6084/m9.figshare.24237376. The other sources and their links are in `code/acquire/sources.yaml`.

## How to run

The pipeline was written for NCSA Delta and needs a Slurm account and the raw data.

1. Set your paths in `code/v2/config.yaml`, and replace `YOUR_ACCOUNT` in `code/slurm` and `code/tools`.
2. Build the environment from `code/environment_v2.yml`.
3. Submit the jobs in `code/slurm`. The `v2_c0` to `v2_c9` names give the order of the stages.
4. Run the unit tests from the `code` folder with `python -m pytest v2/tests -q`.

The demo page needs data files that aren't included. `code/v2/demo/make_demo_extract.py` makes `demo_extract.npz` on Delta, and `demo/build_data.py` turns it into the files the page loads. After that, open `demo/index.html` in Chrome or Edge. It works without a server.
