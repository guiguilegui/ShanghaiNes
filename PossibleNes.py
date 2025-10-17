# PossibleNes.py
#
# Description:
# This script is a pre-computation tool for the Shanghai TAS project. Its purpose
# is to determine which tile-pairing strategies are impossible, meaning they
# will always lead to a dead-end state where the board cannot be cleared.
#
# The script employs a backtracking algorithm to systematically try every
# combination of pairing strategies. If a combination fails to solve the board,
# it is recorded. The final output of this script is the `df_imposs` DataFrame,
# which is then used as an input by the main `BruteForceNes.py` solver to
# prune entire branches of its search tree, significantly speeding up the
# optimization process.

import polars as pl
import os
import hashlib
import json
import numpy as np

# ==============================================================================
# --- 1. SETUP AND DATA PREPARATION ---
# ==============================================================================

# This is the primary output of the script, but it's also used as an input
# to filter out pre-calculated impossible strategies during the search.
# This DataFrame is built up over multiple runs of the script.
df_imposs = pl.DataFrame({
    "VecType": ["0A", "0A", "0F", "13", "14", "18", "23", "23"],
    "strat": [0, 2, 2, 0, 1, 0, 0, 1]
})

# Load the base tile structure (ID, position, height).
df_structure = pl.read_csv("StructureID.csv", infer_schema_length=10000)

# Parse the raw hex string representing the tile layout for the "turtle" board.
# Layout for tiles if we wait 0 frames before hitting start on the main menu.
raw_type_str = "0A0F0A0013201808191C03001215022502101C010C0B00161A031F0B200F0312090B1A18180E080D21130E0413101D121C1E1B0C070615010D0E14170D141A07061102110B051D0521091E1604081D06180C23001B15190A0721170A0610220111011C210309120E14190F1E1F1D151020171F081B0D1A171E16190507050F132802042416091F29140C261127041B20"
vec_type = [raw_type_str[i:i+2] for i in range(0, len(raw_type_str), 2)]

# Normalize Season and Flower tiles. In Mahjong Solitaire, any Season tile
# can be matched with any other Season tile, and the same for Flower tiles.
# Type "22": Flowers
# Type "23": Seasons
vec_type = [
    "22" if "22" <= t < "26" else ("23" if t >= "26" else t) for t in vec_type
]

# Create the master DataFrame `df` containing all tile information.
df_structure = df_structure.with_columns(pl.Series(name="Type", values=vec_type))
df = (
    df_structure
    .with_columns(
        IDType=(pl.lit(2) ** pl.int_range(0, pl.len())).over("Type")
    )
    .drop(["row", "col"])
    .rename({"row2": "Row", "col2": "Col", "height": "Height", "id": "id", "Type": "VecType"})
)

# ==============================================================================
# --- 2. HELPER FUNCTIONS ---
# ==============================================================================

def compute_match(df_current):
    """
    Identifies all currently playable tiles and lists their valid pairing strategies.
    A tile is playable if it's not blocked from above or from both left and right sides.
    """
    # A tile is blocked if another tile is directly on top of it.
    df_top = pl.concat([
        df_current.filter(pl.col("Height") == 5).join(df_current.filter(pl.col("Col").is_in([6, 7]) & pl.col("Row").is_in([3, 4])), how="cross", suffix="_top").select(["id", "id_top"]),
        df_current.filter(pl.col("Col").is_in([6, 7]) & pl.col("Row").is_in([3, 4])).join(df_current.filter(pl.col("Height") == 5), how="cross", suffix="_top").select(["id", "id_top"]),
        df_current.join(df_current, on=["Row", "Col"], suffix="_top").filter(pl.col("Height") < pl.col("Height_top")).select(["id", "id_top"])
    ]).unique().filter(pl.col("id") != pl.col("id_top"))

    # A tile is blocked if it has immediate neighbors on both its left and right.
    df_left_right = pl.concat([
        df_current.join(df_current, on=["Row", "Height"], suffix="_right").filter((pl.col("id") != pl.col("id_right")) & (pl.col("Col") + 1 == pl.col("Col_right")))
                  .join(df_current, on=["Row", "Height"], suffix="_left").filter((pl.col("id") != pl.col("id_left")) & (pl.col("Col") - 1 == pl.col("Col_left")))
                  .select(["id_left", "id", "id_right"]),
        # Add hardcoded special cases for non-standard tile adjacencies in the layout.
        pl.DataFrame({
            "id_left": [30, 56, 55], "id": [45, 43, 56], "id_right": [46, 44, 43]
        }).filter(pl.col("id_left").is_in(df_current["id"]) & pl.col("id").is_in(df_current["id"]) & pl.col("id_right").is_in(df_current["id"]))
    ])

    # Playable tiles are those not blocked from above or from both sides.
    df_possible = df_current.filter(~pl.col("id").is_in(df_top["id"])).filter(~pl.col("id").is_in(df_left_right["id"]))

    # Find all possible pairs among the playable tiles and link them to their strategy index.
    curr_match = (
        df_possible.join(df_possible, on="VecType")
        .filter(pl.col("id") < pl.col("id_right"))
        .select("id", "x", "y", "id_right", "x_right", "y_right", "VecType")
        .with_columns(pl.col("VecType").count().over("VecType").alias("row_count"))
        .join(df_strat2, on=["id", "id_right", "VecType"])
        .sort("row_count", "strat", "VecType", descending=[True, False, False])
    )
    return curr_match

def prune(df_current):
    """
    Recursively removes 'forced' or 'obvious' pairs from the board to simplify the state.
    An obvious match is one where there is only 2 of the 4 original tiles remaining, or
    where all four tiles of that type are available.
    """
    strat2 = (np.array(strat[:len(VecTypeSelect)]) + np.array(StratAdjust)) % 3
    df_insta = pl.DataFrame({"VecType": VecTypeSelect, "strat": strat2}, schema=[("VecType", pl.String), ("strat", pl.Int64)])

    # Continuously prune until no more obvious matches can be made in an iteration.
    while True:
        num_tiles_before = len(df_current)
        curr_match = compute_match(df_current)
        
        # Identify matches that are either forced by the current strategy or have all 4 tiles free.
        df_instamatch = pl.concat([
            curr_match.join(df_insta, on=["VecType", "strat"], how="semi"),
            curr_match.filter(pl.col("row_count") == 4)
        ])
        instamatch_ids = df_instamatch["id"].to_list() + df_instamatch["id_right"].to_list()

        if not instamatch_ids:
            break
        
        df_current = df_current.filter(~pl.col("id").is_in(instamatch_ids))
        
        if len(df_current) == num_tiles_before:
            break
            
    return df_current

# ==============================================================================
# --- 3. BACKTRACKING SOLVER ---
# ==============================================================================

# Pre-calculate all possible ways to pair up four tiles of the same type.
# For each type, there are 3 unique strategies for making two pairs.
df_match = df.join(df, on="VecType", suffix="2").filter(pl.col("id") < pl.col("id2")).select("id", "id2", "VecType")
df_strat = (
    df_match.join(df_match, on="VecType")
    .filter((pl.col("id") < pl.col("id_right")) & (pl.col("id2") != pl.col("id_right")) & (pl.col("id2") != pl.col("id2_right")))
    .with_columns(strat=pl.int_range(pl.len()).over("VecType"))
    .rename({"id_right": "id3", "id2_right": "id4"})
)
df_strat2 = pl.concat([
    df_strat.select(["id", "id2", "strat", "VecType"]).rename({"id2": "id_right"}),
    df_strat.select(["id3", "id4", "strat", "VecType"]).rename({"id3": "id", "id4": "id_right"})
]).join(df_imposs, on=["VecType", "strat"], how="anti")

# --- Initialize Solver State ---
# These lists track the current path down the decision tree of the backtracking algorithm.
strat = [0] * 36         # The chosen strategy (0, 1, or 2) for each level of the search.
VecTypeSelect = []       # The sequence of tile types chosen to match.
StratAdjust = []         # An adjustment factor for the strategy index.
past_match = [[]] * 36   # Cache for board states at each level.

# Cache of board states (hashed) that are known to lead to a dead end.
impossibles_match = []
df_insta_all = pl.DataFrame()

# --- Main Solver Loop ---
df_current = df
while len(df_current) > 0:
    # Step A: Prune the board to simplify the current state.
    df_current = prune(df)
    
    # Step B: Identify the next set of possible moves.
    curr_match = compute_match(df_current)
    df_NewVecType = curr_match.filter(~pl.col('VecType').is_in(VecTypeSelect))
    
    # Step C: Check for dead ends using a hash of the board state.
    # We hash the remaining tile IDs to create a unique signature for this state.
    list_id_match = hashlib.md5(json.dumps(df_current["id"].to_list(), sort_keys=True).encode('utf-8')).hexdigest()
    i = len(VecTypeSelect)
    
    if len(df_NewVecType) > 0:
        past_match[i] = list_id_match

    backward = False
    if list_id_match in impossibles_match:
        backward = True

    # Step D: Advance the search (if not backtracking).
    if not backward:
        df_VecTypeAgg = df_NewVecType.group_by("VecType", maintain_order=True).agg(pl.col("strat").min())
        
        if len(df_VecTypeAgg) > 0:
            VecTypeSelect.append(df_VecTypeAgg["VecType"][0])
            StratAdjust.append(df_VecTypeAgg["strat"][0])

        df_current = prune(df_current)
        curr_match = compute_match(df_current)
        df_NewVecType = curr_match.filter(~pl.col('VecType').is_in(VecTypeSelect))

    i = len(VecTypeSelect)
    ll = len(df_current)

    if ll == 0:
        print("Solution found for this strategy combination!")
        break
    
    # Step E: Backtrack if the search is stuck.
    if len(df_NewVecType) == 0 or backward:
        i -= 1
        backward = True
        while backward and i >= 0:
            # Mark the previous state as impossible and try the next strategy.
            if past_match[i]:
                impossibles_match.append(past_match[i])
                past_match[i] = []
            
            strat[i] += 1
            
            # If all strategies (0, 1, 2) for this level have failed, backtrack further.
            if strat[i] >= 3:
                i -= 1
            else:
                backward = False

        # If we backtrack past the beginning, the search is exhausted.
        if i < 0:
            print("Search exhausted. No solution found.")
            break

        # Reset the state for the levels we backtracked over.
        for r in range(len(VecTypeSelect) - 1, i, -1):
            strat[r] = 0
            past_match[r] = []
            VecTypeSelect.pop()
            StratAdjust.pop()

    print(*strat, i, ll, sep=",")

# --- 4. OUTPUT RESULTS ---
# The combination of strategies that led to a solution is recorded.
# This script is run for different initial conditions to build up the
# `df_imposs` DataFrame by observing which strategies never succeed.
strat2 = (np.array(strat[:len(VecTypeSelect)]) + np.array(StratAdjust)) % 3
df_insta = pl.DataFrame({
    "VecType": VecTypeSelect,
    "strat": strat2
}, schema=[("VecType", pl.String), ("strat", pl.Int64)]).sort("VecType")

df_insta_all = pl.concat([df_insta, df_insta_all], how="diagonal_relaxed").unique().sort(["VecType", "strat"])

# The resulting DataFrame of impossible combinations can be copied to be
# used in the main brute-force solver.
print("\n--- Impossible Strategy Set ---")
print(df_insta_all)

# Here I would copy the found strategies to an Excel file for documentation.
# df_insta_all.write_clipboard()