# NFL Trade Master

## Overview
CLI application for predicting the value of trades in an NFL fantasy league.
A pre-trained linear regression model scores players based on aggregated play-by-play stats.

## Architecture
```
nfltrademaster/
  linear_regression_player_value_model.joblib  # Pre-trained sklearn LinearRegression
  data_pipeline.py      # Downloads & aggregates nflverse PBP data into player stats
  trade_eval.py         # Main CLI: load data, pick two players, evaluate trade
  top100.py             # Script: generate top 100 highest-value players table
  requirements.txt
```

## Model
- Type: `sklearn.linear_model.LinearRegression`
- 14 input features (per-player season aggregates):
  `passing_yards`, `passing_tds`, `interceptions`, `rushing_yards`, `rushing_tds`,
  `receiving_yards`, `receiving_tds`, `fg_made`, `xp_made`, `total_air_yards`,
  `targets`, `tackles_for_loss`, `sacks`, `special_teams_tackles`
- Output: a single float "trade value" score

## Data Source
- Play-by-play CSVs from https://github.com/nflverse/nflverse-data/releases/tag/pbp
- URL pattern: `https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz`
- The pipeline aggregates per-play rows into per-player season totals.

## Workflows
- **Trade evaluation**: `python trade_eval.py` — prompts for data source (year or CSV path),
  then two player names, and prints predicted trade value for each plus the difference.
- **Top 100 report**: `python top100.py` — prompts for data source, outputs a ranked table
  of the 100 highest-value players.

## Conventions
- Python 3.10+
- Dependencies: pandas, scikit-learn, joblib, tabulate
- All scripts runnable from project root
