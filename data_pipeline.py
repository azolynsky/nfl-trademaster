"""
Data pipeline: download nflverse play-by-play data and aggregate into per-player season stats.
"""

import os
import subprocess
import tempfile
import pandas as pd

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz"

MODEL_FEATURES = [
    "passing_yards", "passing_tds", "interceptions",
    "rushing_yards", "rushing_tds",
    "receiving_yards", "receiving_tds",
    "fg_made", "xp_made",
    "total_air_yards", "targets",
    "tackles_for_loss", "sacks", "special_teams_tackles",
]


def _download_with_curl(url: str) -> str:
    """Download a URL using curl and return the local file path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".csv.gz", delete=False)
    tmp.close()
    subprocess.run(["curl", "-L", "-o", tmp.name, url], check=True)
    return tmp.name


def load_pbp(source: str) -> pd.DataFrame:
    """Load play-by-play data from a year (e.g. '2024') or a CSV file path."""
    if source.isdigit() and len(source) == 4:
        url = PBP_URL.format(year=source)
        local_cache = f"play_by_play_{source}.csv.gz"
        if os.path.exists(local_cache):
            print(f"Loading cached play-by-play data for {source}...")
            df = pd.read_csv(local_cache, low_memory=False)
        else:
            print(f"Downloading play-by-play data for {source}...")
            try:
                df = pd.read_csv(url, low_memory=False)
            except Exception:
                # Fallback: use curl (works around macOS SSL issues)
                print("  (using curl fallback for download)")
                path = _download_with_curl(url)
                df = pd.read_csv(path, low_memory=False)
                os.unlink(path)
    else:
        print(f"Loading play-by-play data from {source}...")
        if source.endswith(".parquet"):
            df = pd.read_parquet(source)
        else:
            df = pd.read_csv(source, low_memory=False)
    print(f"  Loaded {len(df):,} plays.")
    return df


def aggregate_player_stats(pbp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate play-by-play rows into per-player season totals."""
    records = {}

    def _ensure(pid, name):
        if pid not in records:
            records[pid] = {"player_id": pid, "player_name": name, **{f: 0.0 for f in MODEL_FEATURES}}

    for _, row in pbp.iterrows():
        play_type = row.get("play_type", "")

        # --- Passing ---
        passer_id = row.get("passer_player_id")
        if pd.notna(passer_id):
            _ensure(passer_id, row.get("passer_player_name", ""))
            yds = row.get("passing_yards", 0)
            if pd.notna(yds):
                records[passer_id]["passing_yards"] += yds
            if row.get("pass_touchdown") == 1:
                records[passer_id]["passing_tds"] += 1
            if row.get("interception") == 1:
                records[passer_id]["interceptions"] += 1
            air = row.get("air_yards", 0)
            if pd.notna(air):
                records[passer_id]["total_air_yards"] += air

        # --- Rushing ---
        rusher_id = row.get("rusher_player_id")
        if pd.notna(rusher_id):
            _ensure(rusher_id, row.get("rusher_player_name", ""))
            yds = row.get("rushing_yards", 0)
            if pd.notna(yds):
                records[rusher_id]["rushing_yards"] += yds
            if row.get("rush_touchdown") == 1:
                records[rusher_id]["rushing_tds"] += 1

        # --- Receiving ---
        receiver_id = row.get("receiver_player_id")
        if pd.notna(receiver_id):
            _ensure(receiver_id, row.get("receiver_player_name", ""))
            yds = row.get("receiving_yards", 0)
            if pd.notna(yds):
                records[receiver_id]["receiving_yards"] += yds
            if row.get("pass_touchdown") == 1 and pd.notna(receiver_id):
                records[receiver_id]["receiving_tds"] += 1
            records[receiver_id]["targets"] += 1

        # --- Field Goals ---
        if row.get("field_goal_attempt") == 1 and row.get("field_goal_result") == "made":
            kicker_id = row.get("kicker_player_id")
            if pd.notna(kicker_id):
                _ensure(kicker_id, row.get("kicker_player_name", ""))
                records[kicker_id]["fg_made"] += 1

        # --- Extra Points ---
        if row.get("extra_point_attempt") == 1 and row.get("extra_point_result") == "good":
            kicker_id = row.get("kicker_player_id")
            if pd.notna(kicker_id):
                _ensure(kicker_id, row.get("kicker_player_name", ""))
                records[kicker_id]["xp_made"] += 1

        # --- Defensive: Tackles for Loss ---
        tfl_id = row.get("tackle_for_loss_1_player_id")
        if pd.notna(tfl_id):
            _ensure(tfl_id, row.get("tackle_for_loss_1_player_name", ""))
            records[tfl_id]["tackles_for_loss"] += 1
        tfl_id2 = row.get("tackle_for_loss_2_player_id")
        if pd.notna(tfl_id2):
            _ensure(tfl_id2, row.get("tackle_for_loss_2_player_name", ""))
            records[tfl_id2]["tackles_for_loss"] += 1

        # --- Defensive: Sacks ---
        if row.get("sack") == 1:
            for col_id, col_name in [
                ("sack_player_id", "sack_player_name"),
                ("half_sack_1_player_id", "half_sack_1_player_name"),
                ("half_sack_2_player_id", "half_sack_2_player_name"),
            ]:
                sid = row.get(col_id)
                if pd.notna(sid):
                    _ensure(sid, row.get(col_name, ""))
                    records[sid]["sacks"] += 0.5 if "half" in col_id else 1.0

        # --- Special Teams Tackles ---
        if play_type in ("punt", "kickoff"):
            for prefix in [
                "tackle_with_assist_1", "tackle_with_assist_2",
                "solo_tackle_1", "solo_tackle_2",
            ]:
                tid = row.get(f"{prefix}_player_id")
                if pd.notna(tid):
                    _ensure(tid, row.get(f"{prefix}_player_name", ""))
                    records[tid]["special_teams_tackles"] += 1

    df = pd.DataFrame(records.values())
    if df.empty:
        return df
    df = df.sort_values("player_name").reset_index(drop=True)
    return df


def aggregate_player_stats_fast(pbp: pd.DataFrame) -> pd.DataFrame:
    """Vectorized aggregation — much faster than row-by-row iteration."""
    frames = []

    # --- Passing stats (keyed on passer) ---
    mask = pbp["passer_player_id"].notna()
    if mask.any():
        passing = pbp.loc[mask].copy()
        passing["passing_yards"] = passing["passing_yards"].fillna(0)
        passing["_passing_tds"] = (passing["pass_touchdown"] == 1).astype(int)
        passing["_interceptions"] = (passing["interception"] == 1).astype(int)
        passing["_air_yards"] = passing["air_yards"].fillna(0)
        g = passing.groupby(["passer_player_id", "passer_player_name"], as_index=False).agg(
            passing_yards=("passing_yards", "sum"),
            passing_tds=("_passing_tds", "sum"),
            interceptions=("_interceptions", "sum"),
            total_air_yards=("_air_yards", "sum"),
        )
        g = g.rename(columns={"passer_player_id": "player_id", "passer_player_name": "player_name"})
        frames.append(g)

    # --- Rushing stats (keyed on rusher) ---
    mask = pbp["rusher_player_id"].notna()
    if mask.any():
        rushing = pbp.loc[mask].copy()
        rushing["rushing_yards"] = rushing["rushing_yards"].fillna(0)
        rushing["_rushing_tds"] = (rushing["rush_touchdown"] == 1).astype(int)
        g = rushing.groupby(["rusher_player_id", "rusher_player_name"], as_index=False).agg(
            rushing_yards=("rushing_yards", "sum"),
            rushing_tds=("_rushing_tds", "sum"),
        )
        g = g.rename(columns={"rusher_player_id": "player_id", "rusher_player_name": "player_name"})
        frames.append(g)

    # --- Receiving stats (keyed on receiver) ---
    mask = pbp["receiver_player_id"].notna()
    if mask.any():
        receiving = pbp.loc[mask].copy()
        receiving["receiving_yards"] = receiving["receiving_yards"].fillna(0)
        receiving["_receiving_tds"] = (receiving["pass_touchdown"] == 1).astype(int)
        receiving["_targets"] = 1
        g = receiving.groupby(["receiver_player_id", "receiver_player_name"], as_index=False).agg(
            receiving_yards=("receiving_yards", "sum"),
            receiving_tds=("_receiving_tds", "sum"),
            targets=("_targets", "sum"),
        )
        g = g.rename(columns={"receiver_player_id": "player_id", "receiver_player_name": "player_name"})
        frames.append(g)

    # --- Kicking: Field Goals ---
    mask = (pbp["field_goal_attempt"] == 1) & (pbp["field_goal_result"] == "made") & pbp["kicker_player_id"].notna()
    if mask.any():
        fg = pbp.loc[mask].copy()
        fg["_fg"] = 1
        g = fg.groupby(["kicker_player_id", "kicker_player_name"], as_index=False).agg(fg_made=("_fg", "sum"))
        g = g.rename(columns={"kicker_player_id": "player_id", "kicker_player_name": "player_name"})
        frames.append(g)

    # --- Kicking: Extra Points ---
    mask = (pbp["extra_point_attempt"] == 1) & (pbp["extra_point_result"] == "good") & pbp["kicker_player_id"].notna()
    if mask.any():
        xp = pbp.loc[mask].copy()
        xp["_xp"] = 1
        g = xp.groupby(["kicker_player_id", "kicker_player_name"], as_index=False).agg(xp_made=("_xp", "sum"))
        g = g.rename(columns={"kicker_player_id": "player_id", "kicker_player_name": "player_name"})
        frames.append(g)

    # --- Tackles for Loss ---
    for col_id, col_name in [
        ("tackle_for_loss_1_player_id", "tackle_for_loss_1_player_name"),
        ("tackle_for_loss_2_player_id", "tackle_for_loss_2_player_name"),
    ]:
        if col_id in pbp.columns:
            mask = pbp[col_id].notna()
            if mask.any():
                tfl = pbp.loc[mask].copy()
                tfl["_tfl"] = 1
                g = tfl.groupby([col_id, col_name], as_index=False).agg(tackles_for_loss=("_tfl", "sum"))
                g = g.rename(columns={col_id: "player_id", col_name: "player_name"})
                frames.append(g)

    # --- Sacks ---
    sack_plays = pbp[pbp["sack"] == 1]
    for col_id, col_name, weight in [
        ("sack_player_id", "sack_player_name", 1.0),
        ("half_sack_1_player_id", "half_sack_1_player_name", 0.5),
        ("half_sack_2_player_id", "half_sack_2_player_name", 0.5),
    ]:
        if col_id in sack_plays.columns:
            mask = sack_plays[col_id].notna()
            if mask.any():
                s = sack_plays.loc[mask].copy()
                s["_sacks"] = weight
                g = s.groupby([col_id, col_name], as_index=False).agg(sacks=("_sacks", "sum"))
                g = g.rename(columns={col_id: "player_id", col_name: "player_name"})
                frames.append(g)

    # --- Special Teams Tackles ---
    st_plays = pbp[pbp["play_type"].isin(["punt", "kickoff"])]
    for prefix in ["tackle_with_assist_1", "tackle_with_assist_2", "solo_tackle_1", "solo_tackle_2"]:
        col_id = f"{prefix}_player_id"
        col_name = f"{prefix}_player_name"
        if col_id in st_plays.columns:
            mask = st_plays[col_id].notna()
            if mask.any():
                st = st_plays.loc[mask].copy()
                st["_st"] = 1
                g = st.groupby([col_id, col_name], as_index=False).agg(special_teams_tackles=("_st", "sum"))
                g = g.rename(columns={col_id: "player_id", col_name: "player_name"})
                frames.append(g)

    if not frames:
        return pd.DataFrame(columns=["player_id", "player_name"] + MODEL_FEATURES)

    # Merge all frames by player_id, summing stats
    combined = pd.concat(frames, ignore_index=True)
    # Some players may appear with slightly different name strings; group by id and take first name
    stat_cols = [c for c in combined.columns if c not in ("player_id", "player_name")]
    agg_dict = {c: "sum" for c in stat_cols}
    agg_dict["player_name"] = "first"
    result = combined.groupby("player_id", as_index=False).agg(agg_dict)

    # Ensure all model feature columns exist
    for f in MODEL_FEATURES:
        if f not in result.columns:
            result[f] = 0.0
    result[MODEL_FEATURES] = result[MODEL_FEATURES].fillna(0.0)

    result = result.sort_values("player_name").reset_index(drop=True)
    return result[["player_id", "player_name"] + MODEL_FEATURES]


def get_player_stats(source: str) -> pd.DataFrame:
    """End-to-end: load PBP data and return per-player stats table."""
    pbp = load_pbp(source)
    print("Aggregating player stats...")
    stats = aggregate_player_stats_fast(pbp)
    print(f"  Found {len(stats):,} players.")
    return stats
