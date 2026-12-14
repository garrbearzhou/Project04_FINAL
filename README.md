# Food insecurity and scarce food aid in North Carolina


This project asks two questions. Can a model built from public county data predict the food-insecurity rate in North Carolina's 100 counties? When there is not enough food aid to cover every county, does that prediction change who receives help, and does the reward used to train a reinforcement-learning agent change who is left out?


The submitted experiment answers both with one dataset and a small, inspectable simulation. A ridge regression predicts the county rate. A five-county truck environment then compares simple allocation rules with two tabular Q-learning agents. One agent is rewarded for meals delivered. The other is rewarded for reducing the worst shortfall.


The prediction is useful against a mean baseline, and it still misses the hungriest counties. On the allocation test that miss does not move a single truck. The choice of reward does. Rewarding meals feeds more people and usually skips Hyde County. Rewarding a lower worst-county shortfall covers Hyde and feeds fewer people overall.


An optional Streamlit lab places food pantries on a map and adjusts SNAP and WIC income limits. That lab is for exploration. The numbers in the results section come from `python run_project.py`, which does not include pantries, SNAP, or WIC.


## The result in short


| Question | What the run showed |
| --- | --- |
| Does the model beat guessing the average rate? | Yes. Ridge mean absolute error is 0.792 percentage points. The mean baseline is 1.518. |
| Where is the model wrong? | It underpredicts the highest-need counties. Hyde is the largest miss: 21.6% actual, 16.5% predicted. |
| Does that error change a proportional truck assignment? | No. Assigning trucks in proportion to the predicted rate and in proportion to the true rate produced the same plan. Hyde's share stays below one truck beside Mecklenburg. |
| Does the learning reward matter? | Yes. The meal reward delivered about 29,000 more meals than the shortfall reward and, on average, left Hyde almost uncovered. The shortfall reward covered Hyde and had the best worst-county coverage, 0.265. |


Coverage in the table below is a fraction of that county's generated need. A value of 0.183 means about 18% of need was met. Figures are the mean over 10 random seeds. The standard deviation is in parentheses. The full printout is `results/allocation_report.txt`.


| Policy | Meals | Worst-county coverage | Gini | Hyde coverage |
| --- | ---: | ---: | ---: | ---: |
| Equal | 80,652 (151) | 0.183 (0.005) | 0.212 (0.003) | 1.000 (0.000) |
| Q-learning, shortfall reward | 84,660 (6,454) | 0.265 (0.108) | 0.219 (0.012) | 1.000 (0.000) |
| Proportional to the prediction | 110,742 (0) | 0.000 (0.000) | 0.509 (0.004) | 0.000 (0.000) |
| Proportional to the true rate | 110,742 (0) | 0.000 (0.000) | 0.509 (0.004) | 0.000 (0.000) |
| Q-learning, meal reward | 114,126 (6,067) | 0.000 (0.000) | 0.640 (0.129) | 0.129 (0.319) |
| Greedy on the current shortfall | 120,099 (575) | 0.000 (0.000) | 0.777 (0.025) | 0.000 (0.000) |


Gini is an inequality score for the five coverage values. Zero would mean every county was covered to the same fraction. Higher means the food was concentrated in fewer counties.


![Policy comparison](results/policy_comparison.png)


## Question


Counties with high food insecurity are not always the counties a scarce program can serve efficiently. A truck unloads more food in a large county than in a small one. A model can also be wrong in a small county by several percentage points without that error being large enough to change an integer assignment.


The project separates those effects:


1. Predict the 2025 food-insecurity rate for all 100 North Carolina counties from other public county measures.
2. Hold out a five-county set that includes the worst prediction, a very rural county, a very urban county, and a low-need county.
3. Give that set fewer truckloads than its weekly need, and compare rules, including two learned ones.


## How the project changed


The first version tried to do too much at once: a model, a learned allocator, household agents, and a Pygame screen. The first learned policies could match a simple rule on total food and still do worse on the county that was left shortest. A later version put all 100 counties on a road network, routed trucks with A* from real food-bank hubs, and trained a linear Q-learning agent. Routing reduced meal-miles. It did not produce a fairer or more reliable learned policy. Proportional allocation remained the stronger fairness baseline, and the learned agents did not beat it.


That negative result set the submitted scope. The graded program is a model comparison on all 100 counties and a tabular Q-learning comparison on five counties, small enough that the state can be inspected. A*, household agents, and Pygame stayed in the repository as earlier iterations. They are not what `run_project.py` runs.


The interactive lab came after the experiment. It started as a way to replay the truck rules, then changed, at my request, from "how many trucks" into pantry locations plus SNAP and WIC settings. The experiment files were not retrained for that lab.


## Run it


Use Python 3.12 from the `Project04_FINAL` folder.


```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py
```


`run_project.py` writes the model report, the allocation report, the tables, and the plots. The first time Streamlit starts it may ask for an email address. Press Enter to skip that prompt.


The lab loads a saved Q-table instead of training inside the browser. If `results/q_tables.pkl` is not already in the repository, create it once:


```bash
python src/export_agent.py
streamlit run app/app.py
```


`export_agent.py` trains the two agents for one seed and saves them. It also prints the model report again. The saved agents are seed 0 only. They will not match the 10-seed means in the table above.


`requirements.txt` is pinned at:


```text
pygame==2.6.1
pandas==2.2.3
numpy==2.1.3
scikit-learn==1.5.2
matplotlib==3.9.2
requests==2.32.3
streamlit==1.41.1
folium==0.17.0
streamlit-folium==0.22.1
```


Pygame is there because the first screen used it. The current screen is Streamlit. The map tiles come from OpenStreetMap, so the lab needs a network connection. The plots in `results/` do not.


## Repository layout


```text
Project04_FINAL/
├── run_project.py          # submitted entry point
├── requirements.txt
├── README.md
├── RESEARCH_LOG.md
├── app/
│   └── app.py              # optional Streamlit lab
├── src/
│   ├── data_prep.py        # download and clean the county file
│   ├── model.py            # model comparison and out-of-fold predictions
│   ├── env.py              # five-county truck environment
│   ├── agent.py            # tabular Q-learning
│   ├── experiments.py      # 10-seed comparison
│   ├── export_agent.py     # save one Q-table for the lab
│   ├── interactive.py      # lab scenario: pantries, SNAP, WIC
│   └── locations.py        # approximate county-seat coordinates
├── data/
│   ├── raw/                # full national file; gitignored
│   └── processed/          # North Carolina tables used by the reports
└── results/                # reports, CSVs, and plots from the submitted run
```


Commit `data/processed/` and `results/`, including `q_tables.pkl` if the lab is part of the repository. Do not commit `.venv`, `.idea`, or the national raw CSV. `src/data_prep.py` can download that file again from the pinned URL in [Sources](#sources).


## Earlier files and iterations


These files may still be in the project root. They are not the submitted program. Running them will not reproduce the tables in this README.


| File | Iteration | Why it is still here | Do not treat it as the result |
| --- | --- | --- | --- |
| `data_ml.py` | First model script | Downloaded the county file and compared models before the `src/` layout existed | The first run failed until the CSV header was fixed. Superseded by `src/data_prep.py` and `src/model.py`. |
| `experiments.py` in the project root, if present | First allocation experiments | 8-county Q-learning, then the 100-county comparison | Superseded by `src/experiments.py`. |
| `simulation.py` | Early truck or household simulation | Held an earlier environment | `run_project.py` does not import it. |
| `routing.py` | 100-county A* routing | Routed food from food-bank hubs and tested an eastern road closure | Miles fell and the worst-county shortfall got worse. Not part of the graded run. |
| `main.py` | Pygame screen | Showed an early policy on a window | The window clipped, and the current interface is `app/app.py`. |


The 100-county routing iteration used approximate routes from Mills River (MANNA FoodBank), Charlotte (Second Harvest Metrolina), Winston-Salem, Raleigh, Greenville, and Wilmington. It is documented in `RESEARCH_LOG.md` as a negative result. It is not rerun by `run_project.py`.


## Data


The source is the 2025 County Health Rankings analytic file. The downloaded file has two header rows. Row 0 is a human label. Row 1 holds the machine names (`countycode`, `v139_rawvalue`, and so on). The loader uses `header=1`. Keeping row 0 as the header was the bug behind the first failed run.


The target is `v139_rawvalue`, the food-insecurity rate. The predictors are child poverty (`v024`), median household income (`v063`), unemployment (`v023`), limited access to healthy foods (`v083`), percent rural (`v058`), and the log of population (`v051`). Many rates are stored as fractions between 0 and 1. If the median of a column is at most 1.5, the loader converts it to a percent. Missing codes such as -9999 and -8888 are removed. The North Carolina filter keeps rows with state `NC` and a positive county code, which is the 100 counties.


The Food Environment Index is not a predictor. It is built partly from food insecurity, so including it would leak the answer into the features.


The Mountains, Piedmont, and Coastal Plain labels are an approximate split used for a region holdout. They are not legal boundaries. The map coordinates in `src/locations.py` are approximate county seats, close enough to place a county on a state map and not survey positions.


## Methods


### Prediction


`src/model.py` compares four models with repeated 5-fold cross-validation, five repeats, seed 42:


| Model | Role |
| --- | --- |
| Mean baseline | Predict the training-fold average for every county. |
| Linear regression | Ordinary least squares on standardized features. |
| Ridge regression | Same linear model with L2 penalty `alpha=1`. This is the model used afterward. |
| Random forest | 300 trees, maximum depth 4, minimum 4 counties per leaf. A constraint so 100 rows are not memorized. |


The cross-validation scores pick the model. A separate 5-fold split, shuffled with seed 42, writes one out-of-fold prediction per county. The allocator uses those predictions, so a county is not scored with a prediction the model made while training on that same county.


A second check drops limited access to healthy foods and refits ridge. Region holdout trains on two regions and tests on the third. Permutation importance shuffles each feature on the held-out fold. Standardized ridge coefficients are reported beside that importance because a coefficient and a permutation score answer different questions. The coefficient is the weight in a scaled linear equation. The permutation score is how much held-out error changes when that column is destroyed.


### Allocation environment


Five counties are chosen from the out-of-fold table by rule, not by hand:


| County | Why it was selected | Actual rate | Predicted rate | Residual | Rural % | Region |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Hyde | High need and the most underpredicted county. It is also the largest absolute error and the highest true rate, so those rules landed on the same county. | 21.6 | 16.47 | -5.13 | 100 | Coastal Plain |
| Union | Lowest true rate | 10.5 | 11.02 | +0.52 | 27.6 | Piedmont |
| Alleghany | Most rural | 18.0 | 17.30 | -0.70 | 100 | Mountains |
| Mecklenburg | Least rural | 11.8 | 12.57 | +0.77 | 0.8 | Piedmont |
| Robeson | Next underprediction after the counties already chosen | 20.4 | 17.94 | -2.46 | 76.0 | Coastal Plain |


Weekly need for a county is `population × rate / 1000`. That unit is the simulation's meal count, not a claim about a particular meal program. Twelve trucks run each week. Capacity before the size adjustment is 837.99, which is 0.35 times the median county need. A truck delivers at most `capacity × efficiency`. Efficiency runs from 0.60 in the smallest county to 1.00 in the largest, on a scale set by population. Twenty-five percent of unmet need carries into the next week. Each week's need is multiplied by a lognormal shock with mean 0 and sigma 0.10 in the log. A run lasts 12 weeks.


Twelve trucks can move about 37% of one typical week of need for these five counties. Scarcity is the point of the comparison. If the trucks could feed everyone, the policies would look the same.


The state seen by Q-learning is the shortfall ratio in each county, cut into three bins at one third and two thirds of need. Five counties and three bins make 243 possible states. The action is which of the five counties receives the next truck. Illegal actions, such as sending a truck to a county that is already full, are masked.


Both agents use a learning rate of 0.15, a discount factor of 0.90, and an exploration rate that falls from 1.0 to 0.05 across 800 episodes. `src/experiments.py` repeats training for 10 seeds. The meal reward is the amount that truck delivered. The shortfall reward is the drop in the worst shortfall ratio, plus 0.35 times the drop in the mean shortfall ratio. The second term gives the agent a learning signal on steps when several counties are tied for worst.


The non-learning rules are equal rotation, trucks in proportion to predicted annual need, trucks in proportion to the true annual rate, and greedy assignment to the county with the largest current shortfall ratio.


### Optional lab


`app/app.py` does not refit the model and does not retrain the agents. The Prediction tab maps all 100 counties by how far the out-of-fold prediction missed. The Allocation tab runs the same five-county week with extra controls:


- Click a blue county, or press its name, to open a pantry. Each pantry has its own slider for the share of that county's new weekly need the pantry covers. A pantry county can also unload a full truck. Gray counties are drawn for geography. The truck simulation only includes the five counties above, because the saved Q-table has five actions.
- SNAP has a gross-income limit, as a percent of the federal poverty line, and an EBT amount. EBT is the card North Carolina uses to deliver SNAP. It is not a second program. The amount slider is the share of an eligible household's modeled weekly need loaded on that card. It is not the statutory dollar allotment. The real maximum allotment for a 3-person household with no net income was $808 a month as of October 1, 2026.
- WIC has its own income limit. The federal gross-income limit is 185% of poverty. The lab treats people who are pregnant, postpartum, infants, or under age 5 as 8% of residents, then applies the income line. The county file has no ages or pregnancies, so this is not a WIC caseload.
- The poverty line is the 2026 guideline for a 3-person household, $27,320 a year. Every county uses that line because the file has no household size. At 200% of poverty the lab's monthly line is $4,553, next to North Carolina's published Food and Nutrition Services line of $4,554. At 185% the annual line is $50,542, the published WIC line for a 3-person household.
- Who falls under a dollar line is estimated by treating incomes as lognormal around the county median, with a spread of 0.75. That spread was not estimated from these counties. A poorer median puts a larger share of households under the same dollar cutoff.


The lab's pinned "before" case starts as trucks only: the income lines can be set, while the EBT amount, the WIC package, and the pantries are off.


## Results


### Model comparison


Scores are from repeated 5-fold cross-validation. MAE is in percentage points of the food-insecurity rate. The values are rounded from `results/model_comparison.csv`.


| Model | MAE mean | MAE std | RMSE mean | R² mean | R² std |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge regression | 0.792 | 0.191 | 1.055 | 0.672 | 0.160 |
| Linear regression | 0.793 | 0.195 | 1.061 | 0.668 | 0.165 |
| Random forest | 0.823 | 0.149 | 1.083 | 0.659 | 0.126 |
| Mean baseline | 1.518 | 0.208 | 1.957 | -0.074 | 0.079 |


Ridge is the model used for the out-of-fold predictions. Linear regression is almost the same. The forest is slightly worse. All three beat the baseline. The R² standard deviation is about 0.16, so one lucky split would have overstated the fit. That is why the project uses repeated folds.


Ridge without the limited-access feature has MAE 0.76. Adding that feature does not help. Its permutation importance is -0.010, which means shuffling the column made held-out error slightly better. The model was not using it as signal.


Region holdout, training on two regions and testing on the third:


| Held-out region | Counties | MAE |
| --- | ---: | ---: |
| Mountains | 23 | 0.91 |
| Piedmont | 35 | 0.75 |
| Coastal Plain | 42 | 0.89 |


Mean residual, prediction minus actual:


| Group | Mean residual |
| --- | ---: |
| More rural | -0.03 |
| Less rural | +0.01 |
| Highest-need quartile | -0.99 |


A negative residual means the model predicted too low. Rural versus less-rural is nearly unbiased on average. The counties that are already the hungriest are underpredicted by about one point as a group, and by much more in individual cases.


Standardized ridge coefficients, and permutation importance averaged over the five held-out folds:


| Feature | Standardized coefficient | Permutation importance |
| --- | ---: | ---: |
| Median household income | -1.563 | 1.437 |
| Percent rural | 0.377 | 0.071 |
| Limited access to healthy foods | 0.266 | -0.010 |
| Log population | 0.257 | 0.051 |
| Unemployment | 0.143 | 0.012 |
| Child poverty | -0.048 | 0.001 |


Income carries the model. Child poverty's coefficient collapses once income is in the equation. That is collinearity, not a finding that child poverty is unrelated to hunger. The two columns move together, and the linear model assigns the shared information to income.


Largest underpredictions:


| County | Actual % | Predicted % |
| --- | ---: | ---: |
| Hyde | 21.6 | 16.5 |
| Robeson | 20.4 | 17.9 |
| Swain | 18.2 | 16.0 |
| Scotland | 19.4 | 17.5 |
| Surry | 17.9 | 16.1 |


![Model diagnostics](results/model_diagnostics.png)


### Allocation


The five-county environment was run for 10 seeds after 800 training episodes each. Twelve trucks cover about 37% of a typical week. Capacity is 837.99.


Read the allocation table in [The result in short](#the-result-in-short) next to these points:


- Equal rotation covers Hyde completely, because Hyde is small, and still leaves some county at 18% coverage. Covering the focus county is not the same as a high worst-county score.
- The shortfall reward also covers Hyde on every seed. Its worst-county coverage, 0.265, is the best of the six policies. The standard deviation is 0.108, so that 27% figure is an average, not a guarantee on every seed. It delivers fewer meals than the proportional rules or the meal reward.
- The meal reward delivers about 29,000 more meals than the shortfall reward (114,126 versus 84,660) and has a worst-county coverage of 0. Hyde's mean coverage under that reward is 0.129, with a standard deviation of 0.319. On a typical seed it skips Hyde. On some seeds it does not.
- Greedy delivers the most meals, 120,099, and has the highest Gini, 0.777. It never covers Hyde in these 10 seeds.
- Proportional to the prediction and proportional to the true rate match to the reported precision: both deliver 110,742.220 meals, both have worst-county coverage 0, and both leave Hyde at 0. The five-point error in Hyde's rate is real. Hyde's population share of the five-county need is still smaller than one truck once Mecklenburg is in the set. Integer trucks hide the error. Robeson is the populous county the model also underpredicts, by 2.5 points, and it is the miss that a finer unit than a whole truck could have shown.
- The Q-learning standard deviations are large. The prose in this README says "on average" for that reason. A single saved Q-table, the one the lab loads, is seed 0. It is not the 10-seed mean.


![Learning curves](results/learning_curves.png)


### What the lab is allowed to claim


Moving the SNAP line changes the estimated share of households under a dollar cutoff, and it changes that share more in a lower-income county than in a higher-income one. Placing a pantry in Hyde and Robeson is the true-rate top two. Placing a pantry in Robeson and Alleghany is the predicted-rate top two, and it misses Hyde. Those are properties of this five-county set and of the assumptions in [Optional lab](#optional-lab). They are not a recommendation for where North Carolina should open a pantry.


## Limitations


- One hundred counties is a small sample. The R² standard deviation of about 0.16 is part of the result.
- The predictors and the target can share upstream surveys and constructions. A low error is an association. It is not evidence that changing income would change the food-insecurity rate by the ridge coefficient.
- The region labels and the map coordinates are approximate.
- The meal unit, the 0.60 to 1.00 unload factor, the 25% carryover, the 12-truck budget, and the lognormal shocks are modeling choices. They are not measured deliveries.
- Tabular Q-learning on 243 states does not extend to 100 counties. The 100-county attempt is why this version stopped at five.
- The identical proportional policies are a fact about integer trucks in this county set. They are not a general proof that prediction error never matters.
- The lab's income shares use an assumed lognormal spread. The WIC reach uses an assumed 8% categorical share. Neither number was fit to North Carolina microdata.
- The learned truck rules inside the lab were trained with no pantries and no benefits, then reused after those programs pay.


## Sources


- County Health Rankings & Roadmaps, 2025 analytic data file. Pinned copy used by the loader: [analytic_data2025.csv at commit 29072c7](https://raw.githubusercontent.com/countyhealthrankings/county_health_measure_calculations/29072c71e7e45b287cce3e444dd8e52fcf99c4b7/complete_datasets/analytic_data2025.csv). Project site: [countyhealthrankings.org](https://www.countyhealthrankings.org/).
- scikit-learn 1.5.2 for the models, repeated cross-validation, out-of-fold prediction, and permutation importance. [scikit-learn.org](https://scikit-learn.org/).
- North Carolina Department of Health and Human Services, DSS-8560 caseworker desk reference, revised October 2026, for the Food and Nutrition Services income lines and the $808 maximum allotment for a 3-person household. [PDF](https://policies.ncdhhs.gov/wp-content/uploads/DSS-8560-Caseworker-Desk-Reference_10.30.2026.pdf).
- U.S. Department of Agriculture, WIC 2026–2027 income eligibility guidelines, effective July 1, 2026. For a 3-person household the notice lists 100% of poverty as $27,320 a year and 185% as $50,542. [Federal Register, April 29, 2026](https://www.federalregister.gov/documents/2026/04/29/2026-08323/special-supplemental-nutrition-program-for-women-infants-and-children-wic-20262027-income).
- Course materials for A* search and for tabular Q-learning. The A* food-bank routing was an earlier iteration. The submitted learner is the tabular update in `src/agent.py`.


## AI use and other help


I used AI as a coding and writing assistant. I did not copy another student's code. The topic, food insecurity and scarce allocation in North Carolina, was mine. I also rejected the first working version as not good enough for a final project, brought the staged plan that kept the model and the five-county learner as the core, and asked to change the screen from truck counts to pantry locations and benefit rules.


Link to Claude chat: https://claude.ai/chat/dac410ac-6310-4679-b2eb-0d2ebcfd779e
I also utilized Cursor to code my project because Claude's daily limit was not enough for me to have as many iterations as I wanted. 
`RESEARCH_LOG.md` is the dated trail. A few lines at the top of that file are intentionally blank so I can add what I did in my own words before I turn the repository in.


