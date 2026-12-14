Course: ADV CS 500: Machine Learning and AI (Mr. Cochran)
Topic: Using ML, RL, and simulation to study food insecurity in North Carolina

This log shows how my questions developed. Entries are dated and sections are marked.

12/07 research question: Could an algorithm help decide where to send limited food resources across North Carolina 
counties, and what values get built into that decision?

Sub-questions:
Which public-data features best predict county-level food insecurity in NC, and where does my model fail?

If an RL agent allocates food using my model's predictions, how much do prediction errors change who gets served?

How do different reward designs (maximize total meals served vs. minimize the worst-off county's shortfall) change the 
agent's behavior?

In a simulation, how do interventions (new pantry, price change, transportation barrier) change who benefits?


12/8 - added in code for data_ml, simulation, main, and experiments. No changes to project idea thus far. 

12/12 - got results of data_ml and experiments to adjust code. Additionally, adjusted the plan for UI

12/13 Research Log below
# Research log


Project 04, ADV CS 500. Predicting North Carolina county food insecurity and comparing ways to allocate food when there is not enough.


This draft was written on December 13, 2026 from the runs I completed and from the design conversation that produced the code. The results match `results/model_report.txt` and `results/allocation_report.txt`. Before I submit, I will fill the four blanks below and delete any sentence that is not something I can say out loud.


1. Why I picked food insecurity, in a few sentences:


   > I've done a lot of work for food insecurity; lots of my extracurricular research is on it and I do a bunch of volunteering regarding it as well


2. What I expected the learned policies to do before I saw the 10-seed table:


   > I expected increased government benefits and pantry placement to significantly improve food insecurity in NC


## December 13, 2026 — The question I kept


I wanted a project that used both prediction and reinforcement learning on something in North Carolina, not a toy grid. The question I kept was: if a model predicts how widespread food insecurity is in each county, does that prediction change where scarce food aid should go, and does the reward used to train an agent change who gets left out?


A* was part of the course and part of an earlier design. It did not stay in the submitted program. The reason is in the iteration below, not a decision to avoid an algorithm.


## Iteration 0 — The county file


The data source is the 2025 County Health Rankings analytic CSV. It has a food-insecurity rate and the other county measures in one table, for every U.S. county. I filter to North Carolina's 100 counties.


The first load failed. Pandas treated the human-readable header as the column names, so `countycode` did not exist, and a fallback path built fake counties named "Synthetic County." The fix was to read the second header row (`header=1`), convert fraction-coded rates to percents, and drop the missing-data codes. After that, the file showed real counties.


I excluded the Food Environment Index on purpose. It is partly calculated from food insecurity, so using it as a predictor would leak the target.


The pinned file URL is in the README sources. The national raw CSV stays out of git. The processed North Carolina tables and the `results/` reports are the files to commit.


## Iteration 1 — A small learner that did not answer the question


The first simulation used a handful of counties, tabular Q-learning, and a Pygame window (`main.py`, with `data_ml.py` and a root-level experiment script). The first learning runs could waste supply on counties that were already served. After that bug was capped, the learned policies delivered about the same total food as the simple rules and still left a worse worst-county shortfall than allocating in proportion to need.


The Pygame window also clipped on the right side of the screen. I did not keep that screen as the thing I would present. Pygame remains in `requirements.txt` because that iteration used it.


What I learned: a working animation and a Q-table are not a result. The result is whether the learned policy beats a simple rule on a measure I can explain.


## Iteration 2 — All 100 counties, hubs, and A*


I pushed the scope up. All 100 counties, approximate county seats, and truck routing with A* from six real food-bank hubs: Mills River (MANNA FoodBank), Charlotte (Second Harvest Metrolina), Winston-Salem, Raleigh, Greenville, and Wilmington. The code for that pass included `routing.py` and a broader experiment script. A linear function approximator replaced the table, because 100 counties do not fit in the 243-state table used later.


The pattern in that run:


- Allocating in proportion to need had the best worst-county shortfall, on the order of 48% of need still unmet under the scarce budget I was using.
- A* cut meal-miles sharply, on the order of 3.67 million down to 2.38 million, and the worst shortfall got worse, on the order of 88% unmet.
- Closing eastern roads roughly doubled the proportional policy's miles, toward 6.85 million, while A* stayed near 2.88 million.
- The learned agents either left food unused or failed to beat proportional allocation on fairness.


Those mile figures belong to that earlier run. If I cite them in the presentation, I will point at the output I saved from it, and I will not mix them into `results/allocation_report.txt`. The submitted numbers are only the five-county run.


This is the negative result that changed the project. A* is good at the question it answers, which is path cost. It did not answer who should receive scarce food. A learned policy on a state I cannot inspect also failed to beat "give trucks in proportion to need." I stopped treating a bigger map as progress.


The files from this iteration can still sit in the project root. `run_project.py` does not import them. The README table lists them so a reader does not run the wrong script.


## Iteration 3 — The submitted experiment


I narrowed to two stages I could defend. Stage 1 predicts all 100 counties. Stage 2 and 3 allocate trucks across five counties with a table I can count: 5 counties, 3 shortfall bins, 243 states, one truck per action.


I ran, from the project folder:


```bash
python run_project.py
```


The model report printed first, then ten seeds, then the allocation table.


**Prediction.** Ridge regression was the best of the four models on repeated 5-fold cross-validation.


| Model | MAE | R² |
| --- | ---: | ---: |
| Ridge | 0.792 ± 0.191 | 0.672 ± 0.160 |
| Linear | 0.793 ± 0.195 | 0.668 ± 0.165 |
| Random forest | 0.823 ± 0.149 | 0.659 ± 0.126 |
| Mean baseline | 1.518 ± 0.208 | -0.074 ± 0.079 |


Ridge without the limited-access column had MAE 0.76. That feature's permutation importance was -0.010. Income's permutation importance was 1.437. Child poverty's coefficient is about zero once income is included. I will describe that as collinearity. I will not say poverty does not matter.


Region holdout MAE was 0.91 in the Mountains (23 counties), 0.75 in the Piedmont (35), and 0.89 on the Coastal Plain (42). The highest-need quartile was underpredicted by 0.99 points on average. Hyde was 21.6% actual versus 16.5% predicted. Robeson was 20.4% versus 17.9%.


The out-of-fold predictions used a separate 5-fold split so the allocator would not see in-sample guesses. The region names are an approximate split, not legal boundaries.


**Allocation.** The five counties and the reasons they were selected:


| County | Reason | Actual | Predicted | Residual |
| --- | --- | ---: | ---: | ---: |
| Hyde | High need and most underpredicted | 21.6 | 16.47 | -5.13 |
| Union | Lowest true rate | 10.5 | 11.02 | +0.52 |
| Alleghany | Most rural | 18.0 | 17.30 | -0.70 |
| Mecklenburg | Least rural | 11.8 | 12.57 | +0.77 |
| Robeson | Next underprediction | 20.4 | 17.94 | -2.46 |


Twelve trucks, capacity 837.99, about 37% of one typical week. Ten seeds. 800 episodes. Learning rate 0.15, discount 0.90, exploration from 1.0 down to 0.05.


| Policy | Meals mean (std) | Worst coverage | Hyde coverage |
| --- | ---: | ---: | ---: |
| Equal | 80,652 (151) | 0.183 | 1.000 |
| Q shortfall reward | 84,660 (6,454) | 0.265 (std 0.108) | 1.000 |
| Proportional to prediction | 110,742 (0) | 0.000 | 0.000 |
| Proportional to true rate | 110,742 (0) | 0.000 | 0.000 |
| Q meal reward | 114,126 (6,067) | 0.000 | 0.129 (std 0.319) |
| Greedy | 120,099 (575) | 0.000 | 0.000 |


Two conclusions:


1. Reward design changed the outcome. The meal reward delivered about 29,000 more meals than the shortfall reward and usually skipped Hyde, because a truck unloads more food in Mecklenburg than in Hyde. The shortfall reward covered Hyde on every seed and had the best worst-county coverage, with a wide seed-to-seed spread. I will say "on average."
2. Prediction error did not change the proportional truck plan. The predicted-rate rule and the true-rate rule printed the same meal total, 110,742.220. Hyde is smaller than one truck in this set. That null result is a limitation of integer trucks. It is not evidence that a 5-point error is harmless. Robeson is the larger county the model also missed.


Equal covers Hyde and still has a worst county at 0.183. "Hyde is covered" and "the worst county is in good shape" are different sentences.


I then ran `python src/export_agent.py` so the lab could load a Q-table. That file is one seed, seed 0. The lab's Q buttons will not match the 10-seed table, and I will say so if I demo them.


## Iteration 4 — The screen, after the experiment


I asked for a Streamlit lab that did not train in the browser. It loads the saved Q-table and the out-of-fold file. I asked for a map and for short explanations on the controls. I then asked to stop treating "trucks per week" as the policy. The policy I wanted was where a pantry goes, and how large SNAP and WIC are. Truck count stayed as the scarce food-bank supply underneath those programs.


The preset policy dropdown was the wrong control for that. I asked to remove it, click pantry counties on the map, set each pantry's impact separately, and replace the single benefit slider with income-limit sliders. The lab now does that. EBT is labeled as the SNAP card, not as its own benefit. WIC uses the 185% poverty line. Both dollar lines use the 2026 3-person guideline, $27,320, because the county file has no household size.


Assumptions I have to be able to point at in the code:


- Incomes are treated as lognormal around the county median with spread 0.75. That spread was not fit to this file.
- WIC's categorical group is assumed to be 8% of residents. The file has no pregnancy or age counts.
- The SNAP dollar checks I used are North Carolina's October 2026 lines: 130% and 200% of poverty, and a $808 maximum allotment for a 3-person household with no net income. The slider is a share of modeled need, not that $808 converted into meals.


The lab is optional relative to the tables. If it fails on the projector, the presentation uses `results/model_diagnostics.png`, `results/policy_comparison.png`, and `results/learning_curves.png`.


## Bugs worth remembering


| What broke | Cause | Fix |
| --- | --- | --- |
| "Synthetic County" and a missing `countycode` | The CSV's first row is a human header | `header=1` in the loader |
| County selection crashed on `_asdict` | Some rows were pandas Series, not named tuples | Convert a Series with `to_dict()` |
| `python src/export_agent.py` could not import `src` | Running a file inside `src/` puts `src/` on the path, not the project root | Insert the project root on `sys.path` before the import |
| Streamlit: `WEEKS` is not defined | The lab used the name without importing it | Import `WEEKS` from `src.interactive` |
| Streamlit: cannot import `STRATEGIES` | `app.py` was updated and `src/interactive.py` was still the previous version | Replace the whole module, not a fragment |
| Benefit and pantry sliders read 0% to 0% | The format rounded values between 0 and 0.40 to 0 | Sliders are integers from 0 to 40 or 0 to 100, displayed with a percent sign, then divided by 100 in the simulation |


