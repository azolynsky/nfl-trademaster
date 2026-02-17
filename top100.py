#!/usr/bin/env python3
"""
NFL Trade Master — Top 100 Players by Predicted Trade Value

Prompts for a season data source and prints the top 100 highest-value players.
"""

import sys
import warnings
import joblib
import pandas as pd
from tabulate import tabulate
from data_pipeline import MODEL_FEATURES, get_player_stats

MODEL_PATH = "linear_regression_player_value_model.joblib"


def main():
    print("=" * 50)
    print("  NFL Trade Master — Top 100 Players")
    print("=" * 50)
    print()

    source = input("Enter season year (e.g. 2024) or path to PBP CSV: ").strip()
    if not source:
        print("No input provided. Exiting.")
        sys.exit(1)

    stats = get_player_stats(source)
    if stats.empty:
        print("No player data found. Exiting.")
        sys.exit(1)

    warnings.filterwarnings("ignore", category=UserWarning)
    model = joblib.load(MODEL_PATH)

    X = stats[MODEL_FEATURES].fillna(0)
    stats = stats.copy()
    stats["trade_value"] = model.predict(X)

    top = stats.nlargest(100, "trade_value").reset_index(drop=True)
    top.index = top.index + 1  # 1-based ranking

    display_cols = ["player_name", "trade_value"] + MODEL_FEATURES
    table = top[display_cols].copy()
    table = table.rename(columns={
        "player_name": "Player",
        "trade_value": "Value",
        "passing_yards": "PassYds",
        "passing_tds": "PassTD",
        "interceptions": "INT",
        "rushing_yards": "RushYds",
        "rushing_tds": "RushTD",
        "receiving_yards": "RecYds",
        "receiving_tds": "RecTD",
        "fg_made": "FG",
        "xp_made": "XP",
        "total_air_yards": "AirYds",
        "targets": "Tgt",
        "tackles_for_loss": "TFL",
        "sacks": "Sacks",
        "special_teams_tackles": "STTkl",
    })
    table["Value"] = table["Value"].map("{:.2f}".format)

    print()
    print(tabulate(table, headers="keys", tablefmt="simple", showindex=True))
    print()


if __name__ == "__main__":
    main()
