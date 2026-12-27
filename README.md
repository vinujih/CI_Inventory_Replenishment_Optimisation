# Inventory Replenishment Optimisation using a Machine-Learning-Supported Genetic Algorithm

## Overview

This project optimises weekly stock ordering for a retail chain. A machine learning model forecasts daily demand, a scenario generator turns the forecast errors into many possible futures, and a genetic algorithm (GA) searches for the order plan that maximises expected profit under a shared budget and store capacity limits.

## The problem

A retailer must decide how many units of each product to order for each store, every week. Ordering too little loses sales, ordering too much wastes money on unsold stock, and demand is uncertain. This project plans 4 weekly orders for 5 stores × 10 products:

- 50 store-product pairs × 4 weeks = **200 decision variables**
- Planning window: 1 to 28 July 2017
- Constraints: a total purchasing budget and a weekly capacity limit per store

## Approach

The system is a pipeline of six modules:

1. **Data preparation:** builds calendar features and sales from one year earlier.
2. **Forecasting model:** a gradient-boosted tree model (scikit-learn `HistGradientBoostingRegressor`), trained on 2014 to 2016 and tested on 2017.
3. **Scenario generator:** creates 1,000 demand scenarios from the forecast and its past errors (500 for training the GA, 500 for validation).
4. **Fitness evaluator:** simulates each order plan day by day and returns mean profit minus penalties for broken constraints.
5. **GA optimiser:** a real-valued GA (PyGAD) with a 200-gene chromosome, tournament selection, uniform crossover and elitism.
6. **Evaluation:** compares the best plan with a baseline ("order 95% of the forecast every week") on unseen scenarios and on the real 2017 demand.

## Dataset

[Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data) (Kaggle). Download `train.csv` and place it in the project root. The data are not stored in this repository because they are third-party competition data.

## Repository contents

| File | Purpose |
|---|---|
| `01_explore.ipynb` | Data exploration: trends, seasonality, store and product differences |
| `02_define_problem.ipynb` | Selects the 5 stores × 10 products subset and records the assumptions |
| `03_forecasting.ipynb` | Trains and evaluates the demand forecasting model |
| `04_scenarios.ipynb` | Generates the 1,000 demand scenarios |
| `05_fitness_test.ipynb` | Tests the fitness function and constraints on hand-built plans |
| `06_run_ga.ipynb` | GA with a random initial population |
| `07_seeded_ga.ipynb` | GA with a seeded initial population |
| `08_multi_seed.ipynb` | Repeats the seeded GA over five random seeds |
| `09_sensitivity.ipynb` | Tests changed budgets, prices and holding costs |
| `inventory_model.py` | Simulator, penalty and fitness functions used by the GA notebooks |
| `requirements.txt` | Python package versions |

## Setup

Developed with Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate        # on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run the notebooks in numerical order (01 to 09). Notebooks 02 to 04 create the files that `inventory_model.py` needs (`data_subset.csv`, `forecast_2017.csv`, `scenarios.npy`, `actual_demand.npy`, `forecast_demand.npy`, `pairs.csv`), so they must be run first. GA runs take roughly 3 to 9 minutes each. Random seeds are fixed for reproducibility.

## Key results

| Method | Gain over baseline (validation scenarios) |
|---|---|
| GA, random start | −1.01% |
| GA, seeded start | +0.42% |

- The forecasting model had a mean absolute error of 6.23 units/day against 8.43 for a "same as last year" benchmark.
- The seeded GA's gain was stable across five seeds (+0.40% to +0.44%) and held in all six sensitivity cases.
- On the single real 2017 demand path, the difference from the baseline was within noise (−0.12% to +0.10% across seeds), so the evidence supports an improvement in simulated expected profit, not a proven real-world saving.

## Limitations

- Prices, costs, capacity and starting stock are assumptions, since the dataset contains only sales.
- The demand simulator is slightly overconfident (82% coverage against a 90% target).
- Only one planning window and a subset of the stores and products were tested.
- The GA was not compared against an exact or stochastic-programming solver.
