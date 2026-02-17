# NFL Trade Master

A CLI tool for evaluating NFL fantasy trade values. It uses a pre-trained linear regression model to score players based on aggregated play-by-play stats from [nflverse](https://github.com/nflverse/nflverse-data).

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

### Dependencies

- pandas
- scikit-learn
- joblib
- tabulate

## Usage

### Trade Evaluation

Compare the predicted trade value of two players:

```bash
python trade_eval.py
```

You'll be prompted for:
1. A data source — either a season year (e.g. `2024`) or a path to a local play-by-play CSV
2. Two player names to compare

The tool prints each player's predicted value and a verdict on who wins the trade.

### Top 100 Players

Generate a ranked table of the 100 highest-value players for a given season:

```bash
python top100.py
```

## How It Works

1. **Data ingestion** — Play-by-play data is downloaded from nflverse (or loaded from a local file) and aggregated into per-player season totals.
2. **Feature extraction** — 14 statistical features are computed per player:
   passing yards, passing TDs, interceptions, rushing yards, rushing TDs, receiving yards, receiving TDs, field goals made, extra points made, total air yards, targets, tackles for loss, sacks, and special teams tackles.
3. **Prediction** — A pre-trained `sklearn` `LinearRegression` model (`linear_regression_player_value_model.joblib`) maps those features to a single trade value score.

## Project Structure

```
nfltrademaster/
  linear_regression_player_value_model.joblib  # Pre-trained model
  data_pipeline.py      # Downloads & aggregates nflverse PBP data
  trade_eval.py         # Trade evaluation CLI
  top100.py             # Top 100 players report
  requirements.txt
```
