#!/usr/bin/env python3
"""
NFL Trade Master — Trade Evaluation CLI

Prompts for a season data source, two player names, and outputs predicted trade values.
"""

import sys
import warnings
import joblib
import pandas as pd
from data_pipeline import MODEL_FEATURES, get_player_stats

MODEL_PATH = "linear_regression_player_value_model.joblib"


def load_model():
    warnings.filterwarnings("ignore", category=UserWarning)
    return joblib.load(MODEL_PATH)


def predict_values(model, stats: pd.DataFrame) -> pd.DataFrame:
    """Add a 'trade_value' column to the stats DataFrame."""
    X = stats[MODEL_FEATURES].fillna(0)
    stats = stats.copy()
    stats["trade_value"] = model.predict(X)
    return stats


def find_player(stats: pd.DataFrame, query: str) -> pd.DataFrame:
    """Find players matching the query (case-insensitive substring)."""
    mask = stats["player_name"].str.lower().str.contains(query.lower(), na=False)
    return stats[mask]


def main():
    print("=" * 50)
    print("  NFL Trade Master — Trade Evaluator")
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

    model = load_model()
    stats = predict_values(model, stats)

    print()
    print("-" * 50)
    player1_query = input("Enter Player 1 name: ").strip()
    matches1 = find_player(stats, player1_query)
    if matches1.empty:
        print(f"No players found matching '{player1_query}'.")
        sys.exit(1)
    if len(matches1) > 1:
        print("Multiple matches found:")
        for i, (_, row) in enumerate(matches1.iterrows()):
            print(f"  [{i}] {row['player_name']}")
        choice = int(input("Select number: ").strip())
        p1 = matches1.iloc[choice]
    else:
        p1 = matches1.iloc[0]

    print(f"  Selected: {p1['player_name']}")
    print()

    player2_query = input("Enter Player 2 name: ").strip()
    matches2 = find_player(stats, player2_query)
    if matches2.empty:
        print(f"No players found matching '{player2_query}'.")
        sys.exit(1)
    if len(matches2) > 1:
        print("Multiple matches found:")
        for i, (_, row) in enumerate(matches2.iterrows()):
            print(f"  [{i}] {row['player_name']}")
        choice = int(input("Select number: ").strip())
        p2 = matches2.iloc[choice]
    else:
        p2 = matches2.iloc[0]

    print(f"  Selected: {p2['player_name']}")
    print()

    # --- Results ---
    print("=" * 50)
    print("  TRADE VALUE COMPARISON")
    print("=" * 50)
    print(f"  {p1['player_name']:<25} Value: {p1['trade_value']:>8.2f}")
    print(f"  {p2['player_name']:<25} Value: {p2['trade_value']:>8.2f}")
    print("-" * 50)

    diff = p1["trade_value"] - p2["trade_value"]
    if abs(diff) < 0.5:
        print("  Verdict: Roughly equal trade value.")
    elif diff > 0:
        print(f"  Verdict: {p1['player_name']} is more valuable by {diff:.2f} points.")
        print(f"  The team receiving {p1['player_name']} wins this trade.")
    else:
        print(f"  Verdict: {p2['player_name']} is more valuable by {-diff:.2f} points.")
        print(f"  The team receiving {p2['player_name']} wins this trade.")
    print()


if __name__ == "__main__":
    main()
