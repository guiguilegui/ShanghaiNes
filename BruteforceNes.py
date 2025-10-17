# BruteforceNes.py
#
# Description:
# This script is a brute-force, heuristic-based solver designed to find the
# optimal path for a Tool-Assisted Speedrun (TAS) of the NES game "Shanghai".
# The goal is to clear the board in the minimum number of in-game frames.
#
# The algorithm uses a heuristic search strategy, similar to A*, to explore
# possible move combinations. It maintains a set of all possible game states,
# continuously expanding the most promising ones (those with the lowest frame
# count) until a full solution is found.
#
# Key Libraries:
# - polars: A high-performance DataFrame library used for managing and
#           manipulating game states and tile data efficiently.
# - os: Used for interacting with the file system.

import polars as pl
import os

# ==============================================================================
# --- 1. SETUP AND INITIAL DATA PREPARATION ---
# ==============================================================================

# Load the initial tile structure from a CSV file.
# This file defines the 3D layout of the Mahjong board (row, column, height) for the "turtle" layout.
df_structure = pl.read_csv("StructureID.csv", infer_schema_length=10000)

# --- Parse Tile Types ---
# The raw hex string represents the sequence of tile types.
# Each 2-character string is a hex code for a specific tile type.
# The hex values are to be copied from RAM at address 0x0400 to 0x48F
# Layout for tiles if we wait 0 frames before hitting start on the main menu.
raw_type_str = "0A0F0A0013201808191C03001215022502101C010C0B00161A031F0B200F0312090B1A18180E080D21130E0413101D121C1E1B0C070615010D0E14170D141A07061102110B051D0521091E1604081D06180C23001B15190A0721170A0610220111011C210309120E14190F1E1F1D151020171F081B0D1A171E16190507050F132802042416091F29140C261127041B20"
# Layout for tiles if we wait 1 frame before hitting start on the main menu. (Uncomment to use)
# raw_type_str = "0B0F0B0013201809191C04001215032502101C01020C00161A031F0C200F0412090C1A18180E090D21130E0413101D121C1E1B01080615010D0E14170D141A08071103110B061D05210A1E1605091D07180223001B15190A0821170B0710220111021C21040A120E14190F1E1F1D151020171F081B0D1A171E16190607060F1328030524160A1F29140C261127051B20"

# Split the hex string into a list of 2-character tile types.
vec_type = [raw_type_str[i:i+2] for i in range(0, len(raw_type_str), 2)]

# Normalize Season and Flower tiles. In Mahjong Solitaire, any Season tile
# can be matched with any other Season tile, and the same for Flower tiles.
# Type "22": Flowers
# Type "23": Seasons
vec_type = [
    "22" if "22" <= t < "26" else ("23" if t >= "26" else t) for t in vec_type
]

# Add the parsed 'Type' to the main structure DataFrame.
df_structure = df_structure.with_columns(pl.Series(name="Type", values=vec_type))

# --- Create Core DataFrames for the Solver ---

# df_tiles: The primary lookup table for all tiles on the board.
# It includes location, height, ID, and a unique bitmask IDType for state tracking.
df_tiles = (
    df_structure
    .with_columns(
        IDType=(pl.lit(2) ** pl.int_range(0, pl.len())).over("Type")
    )
    .drop(["row", "col"])
    .rename({"row2": "Row", "col2": "Col", "height": "Height", "id": "ID"})
)

# df_id_type_key: A helper table to quickly find tile information based on
# its type and bitmask representation.
df_id_type_key2 = (
    df_tiles.join(
        df_tiles,
        on="Type",
        suffix="_2",
        how="inner"
    )
    .filter(pl.col("ID") != pl.col("ID_2"))
    .with_columns(
        SumIDType=pl.col("IDType") + pl.col("IDType_2")
    )
    .select(["ID", "Type", "IDType", "SumIDType"])
)

# The value '15' for SumIDType means that all tiles for this type are still on the play.
df_id_type_key = pl.concat([
    df_id_type_key2,
    df_tiles.select(
        "ID", "Type", "IDType", SumIDType=pl.lit(15)
    )
])

# df_tiles_remaining_w0: Represents the initial state of the game.
# It's a "wide" DataFrame where each column is a tile type, and the value
# is the sum of bitmasks of remaining tiles of that type.
df_tiles_remaining_w0 = (
    df_tiles.select("ID", "IDType", "Type")
    .with_columns(
        Strategy=pl.lit(""),        # The sequence of moves made so far.
        CursorXPos=pl.lit(0x78),     # Initial cursor X position.
        CursorYPos=pl.lit(0x6e),     # Initial cursor Y position.
        TotalFrames=pl.lit(0),       # Total frames elapsed.
        Step=pl.lit(0)               # Number of pairs matched (0 to 72).
    )
    .group_by("Type", "Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step")
    .agg(pl.col("IDType").sum().alias("SumIDType"))
    .sort("Type")
    .pivot(
        values="SumIDType",
        index=["Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step"],
        on="Type"
    )
)

# --- Pre-calculate Game Logic Lookups ---

# df_tile_offsets: Defines the four corners (A, B, C, D) of a tile for clicking.
df_tile_offsets = pl.DataFrame({
    "XOffset": [0, 0, 14, 14],
    "YOffset": [0, 14, 0, 14],
    "Corner": ["A", "B", "C", "D"]
})

# df_imposs: A manually defined list of impossible/suboptimal move combinations to prune the search space.
# For a given tile type, a specific pairing strategy ('strat') is excluded.
# These were found using the file PossibleNes.py and are proper to the wait 0 frames layout.
df_imposs = pl.DataFrame({
    "Type": ["0A", "0A", "0F", "13", "14", "18", "23", "23"],
    "strat": [0, 2, 2, 0, 1, 0, 0, 1]
})

# df_all_possible: Pre-calculates all valid pairs of tiles of the same type,
# excluding the impossible strategies defined above.
df_match = (
    df_tiles
    .join(df_tiles, on="Type", suffix="2")
    .filter(pl.col("ID") < pl.col("ID2"))
    .select("ID", "ID2", "Type")
)

df_strat = (
    df_match.join(df_match, on="Type")
    .filter(
        (pl.col("ID") < pl.col("ID_right")) &
        (pl.col("ID2") != pl.col("ID_right")) &
        (pl.col("ID2") != pl.col("ID2_right"))
    )
    .with_columns(strat=pl.int_range(pl.len()).over("Type"))
    .rename({"ID_right": "ID3", "ID2_right": "ID4"})
)

df_all_possible = pl.concat([
    df_strat.select(["ID", "ID2", "strat", "Type"]).rename({"ID": "ID", "ID2": "ID_2"}),
    df_strat.select(["ID3", "ID4", "strat", "Type"]).rename({"ID3": "ID", "ID4": "ID_2"}),
    df_strat.select(["ID2", "ID", "strat", "Type"]).rename({"ID2": "ID", "ID": "ID_2"}),
    df_strat.select(["ID4", "ID3", "strat", "Type"]).rename({"ID4": "ID", "ID3": "ID_2"}),
]).join(df_imposs, on=["Type", "strat"], how="anti")

# df_outside_corners: Identifies tile corners that are on the outer edge of the
# entire board layout. It is suboptimal to select them so we remove them from play.
df_outside_corners = pl.concat([
    df_tiles.filter(pl.col("Row") == 0).with_columns(Corner=pl.lit("A")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Row") == 0).with_columns(Corner=pl.lit("C")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Row") == 7).with_columns(Corner=pl.lit("B")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Row") == 7).with_columns(Corner=pl.lit("D")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Col") == 0).with_columns(Corner=pl.lit("A")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Col") == 0).with_columns(Corner=pl.lit("B")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Col") == 14).with_columns(Corner=pl.lit("C")).select(["ID", "Corner"]),
    df_tiles.filter(pl.col("Col") == 14).with_columns(Corner=pl.lit("D")).select(["ID", "Corner"])
])


# ==============================================================================
# --- 2. CORE STRATEGY AND MOVE GENERATION LOGIC ---
# ==============================================================================

def apply_strategy(wide_dataset):
    """
    Takes a DataFrame of current game states and generates all valid next states.

    This function is the heart of the solver. It identifies all playable tiles
    for a given game state, finds all valid pairs among them, calculates the
    frame cost for each move, and returns the resulting new game states.

    Args:
        wide_dataset: A polars DataFrame representing the current game state(s).
                      It's "wide" because tile types are columns.

    Returns:
        A polars DataFrame containing all possible next game states, or an empty
        DataFrame if no moves are possible (a dead end). If a solution is found
        (step 72), it returns the final winning strategy.
    """
    # --- Step A: Identify all currently playable tiles ---

    # Unpivot the wide DataFrame to a long format for easier processing.
    # This creates a row for each tile type in each game state.
    df_tiles_remaining_l = (
        wide_dataset.unpivot(
            index=["Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step", "Done", "DeltaFrames", "NextLead"],
            variable_name="Type",
            value_name="SumIDType"
        )
        .join(df_id_type_key, on=["SumIDType", "Type"], how="inner")
        .select(pl.exclude("SumIDType"))
        .join(df_tiles, on=["ID", "IDType", "Type"], how="inner")
    )

    # A tile is playable if no other tile is on top of it.
    # The 'Wow' column flags these tiles.
    df_tiles_remaining_l = df_tiles_remaining_l.with_columns(
        Wow=(pl.col("Height") == pl.col("Height").max().over(["Row", "Col"]))
    )
    
    # The tile at the center of the board has 4 columns underneath so it needs special logic.
    df_tiles_remaining_l = df_tiles_remaining_l.with_columns(
        Wow=(pl.col("Wow") & ~(
            (pl.col("Col").is_in([6, 7])) & (pl.col("Row").is_in([3, 4])) & (pl.col("Height") < 4) &
            (pl.col("Height").over(["Row", "Col"]).filter(pl.col("Height") == 4).count() > 0)
        ))
    )

    # --- Step B: Filter for tiles free on the left or right ---

    # A tile must be free on its left OR right side to be selectable.
    df_left_most = (
        df_tiles_remaining_l
        .with_columns(
            Wow=pl.col("Wow") & (pl.col("Col") == pl.col("Col").min().over(["Row", "Height"]))
        )
        .filter(pl.col("Wow"))
        .drop("Wow", "Col", "Height", "Row")
    )

    df_right_most = (
        df_tiles_remaining_l
        .with_columns(
            Wow=pl.col("Wow") & (pl.col("Col") == pl.col("Col").max().over(["Row", "Height"]))
        )
        .filter(pl.col("Wow"))
        .drop("Wow", "Col", "Height", "Row")
    )

    # Combine left- and right-free tiles to get all possible selectable tiles.
    df_possible = pl.concat([df_left_most, df_right_most]).unique()

    # --- Step C: Generate all valid moves and calculate frame costs ---

    df_match = (
        df_possible.join(
            df_possible,
            on=["Type", "Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step"],
            suffix="_2",
            how="inner"
        )
        .filter(pl.col("ID") != pl.col("ID_2"))
        # Use pre-calculated valid pairs to ensure the match is allowed.
        .join(df_all_possible, how="semi", on=["ID", "ID_2", "Type"])
        # Cross join with offsets to test all 4 corners of each tile.
        .join(df_tile_offsets, how="cross")
        # Ensure the chosen corner is not an unclickable outside corner.
        .join(df_outside_corners, how="anti", on=["ID", "Corner"])
        .join(df_tile_offsets.rename({"XOffset": "XOffset_2", "YOffset": "YOffset_2", "Corner": "Corner_2"}), how="cross")
        .join(df_outside_corners, how="anti", left_on=["ID_2", "Corner_2"], right_on=["ID", "Corner"])
        .with_columns(
            # Calculate the absolute screen coordinates for the two clicks.
            x=pl.col("x") + pl.col("XOffset"),
            y=pl.col("y") + pl.col("YOffset"),
            x_2=(pl.col("x_2") + pl.col("XOffset_2")),
            y_2=(pl.col("y_2") + pl.col("YOffset_2")),
        )
        .with_columns(
            # Calculate frame cost. The cursor moves diagonally, so the cost is
            # the maximum of the X or Y distance (Chebyshev distance), divided by 2 (2 pixels per frame).
            FrameBetween=pl.max_horizontal((pl.col("x_2") - pl.col("x")).abs(), (pl.col("y_2") - pl.col("y")).abs()) / 2,
            Frame=pl.max_horizontal((pl.col("x") - pl.col("CursorXPos")).abs(), (pl.col("y") - pl.col("CursorYPos")).abs()) / 2
        )
        .select(
            pl.col("ID"),
            pl.col("ID_2"),
            # Update the strategy string with the new move.
            Strategy=pl.format("{}{}{};{}{};", pl.col("Strategy"), pl.col("ID"), pl.col("Corner"), pl.col("ID_2"), pl.col("Corner_2")),
            # Update cursor position to the location of the second click.
            CursorXPos=pl.col("x_2"),
            CursorYPos=pl.col("y_2"),
            Step=pl.col("Step") + 1,
            # Update total frames elapsed.
            TotalFrames=pl.col("TotalFrames") + pl.col("Frame") + pl.col("FrameBetween")
        )
        .group_by(["CursorXPos", "CursorYPos", "Strategy", "ID", "ID_2", "Step"])
        .agg(
            pl.col("TotalFrames").min().alias("TotalFrames"),
        )
    )

    # --- Step D: Return the next game states ---

    if len(df_match) > 0 and df_match.item(0, "Step") == 72:
        # A solution is found (72 pairs matched)! Return the winning strategy.
        return df_match.select("Strategy", "CursorXPos", "CursorYPos", "Step", "TotalFrames")
    else:
        # Generate the new "wide" DataFrame representing the board state after the move.
        df_tiles_remaining_w = (
            df_tiles_remaining_l
            .drop("Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step")
            .join(df_match, how="cross")
            # Filter out the two tiles that were just matched.
            .filter((pl.col("ID") != pl.col("ID_right")) & (pl.col("ID") != pl.col("ID_2")))
            .group_by("Type", "Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step")
            .agg(pl.col("IDType").sum().alias("sumIDType"))
            .sort("Type")
            .pivot(
                index=["Strategy", "CursorXPos", "CursorYPos", "TotalFrames", "Step"],
                on="Type",
                values="sumIDType"
            )
        )
        return df_tiles_remaining_w

# ==============================================================================
# --- 3. MAIN SEARCH LOOP ---
# ==============================================================================
# This loop implements the heuristic search algorithm.

# `all_strategy`: It holds all game states.
all_strategy = df_tiles_remaining_w0.with_columns(Done=pl.lit(False))

# `winning_strategy`: Stores the best complete solutions found so far.
winning_strategy = pl.DataFrame({"iteration": [], "Strategy": [], "TotalFrames": []}, schema={"iteration": pl.Int32, "Strategy": pl.Utf8, "TotalFrames": pl.Float64})

# `dead_ends`: Caches game states that are known to lead to a dead end. This
#              is used to prune the search space.
dead_ends = pl.DataFrame()

# `best_result`: The lowest frame count of any solution found so far.
#                Used for branch-and-bound pruning.
best_result = float('inf')
iteration = 1

while True:
    print(f"Iteration: {iteration}")

    # --- Lead Selection Heuristics ---
    # The script uses different sorting strategies to select the next 'lead'
    # (the game state to expand). This prevents getting stuck in local minima
    # and diversifies the search.
    if iteration % 10 == 0:
        # On every 10th iteration, pick a random lead to explore a new path.
        all_strategy = pl.concat([
            (all_strategy
                .filter(~pl.col("Done"))
                .with_columns(DeltaFrames=pl.col("TotalFrames") - pl.col("TotalFrames").min().over("Step"))
                .with_columns(pl.when(pl.int_range(0, pl.len()) == pl.int_range(pl.len()).sample(1)).then(True).otherwise(False).alias('NextLead'))
            ),
            (all_strategy.filter(pl.col("Done")))
        ], how="vertical_relaxed")
    elif iteration % 10 == 1:
        # Prioritize leads with the fewest steps (Breadth-first-like).
        all_strategy = (
            all_strategy.with_columns(DeltaFrames=pl.col("TotalFrames") - pl.col("TotalFrames").min().over("Step"))
            .sort(["Done", "Step", "DeltaFrames"], descending=[False, False, False])
            .with_columns(pl.when(pl.int_range(0, pl.len()) == 0).then(True).otherwise(False).alias('NextLead'))
        )
    elif iteration % 10 == 2:
        # Prioritize leads with the most steps (Depth-first-like).
        all_strategy = (
            all_strategy.with_columns(DeltaFrames=pl.col("TotalFrames") - pl.col("TotalFrames").min().over("Step"))
            .sort(["Done", "Step", "DeltaFrames"], descending=[False, True, False])
            .with_columns(pl.when(pl.int_range(0, pl.len()) == 0).then(True).otherwise(False).alias('NextLead'))
        )
    else:
        # Default: Prioritize leads with the lowest frame count (A*-like).
        all_strategy = (
            all_strategy.with_columns(DeltaFrames=pl.col("TotalFrames") - pl.col("TotalFrames").min().over("Step"))
            .sort(["Done", "DeltaFrames", "Step"], descending=[False, False, False])
            .with_columns(pl.when(pl.int_range(0, pl.len()) == 0).then(True).otherwise(False).alias('NextLead'))
        )

    # If no leads are left to explore, the search is over.
    new_leads = all_strategy.filter(pl.col("NextLead"))
    if len(new_leads) == 0:
        print("No new leads, breaking loop.")
        break
    
    print(f"Testing new lead at step {new_leads['Step'][0]} with {new_leads['DeltaFrames'][0]} delta frames")

    # Expand the selected lead.
    while all_strategy["NextLead"].any():
        all_strategy = all_strategy.with_columns(Done=pl.when(pl.col("NextLead")).then(True).otherwise(pl.col("Done")))
        current_lead = all_strategy.filter(pl.col("NextLead"))
        all_strategy = all_strategy.with_columns(NextLead=pl.lit(False))

        # Generate next possible moves from the current lead.
        new_leads = apply_strategy(current_lead)

        # --- Handle Results ---
        if len(new_leads) == 0:
            # Case 1: Dead End. No moves are possible from this state.
            print(f"Stuck at step {current_lead.item(0, 'Step')}")
            dead_ends = pl.concat([
                current_lead.select(pl.col("^[0-9A-F]{2}$")),
                dead_ends
            ], how="diagonal_relaxed").unique().tail(1)
            print(f"{len(dead_ends)} dead ends cached.")

        elif len(new_leads) > 0 and new_leads.item(0, "Step") == 72:
            # Case 2: Solution Found!
            winning_strategy = pl.concat([winning_strategy, new_leads.with_columns(iteration=pl.lit(iteration)).select("iteration", "Strategy", "TotalFrames")])
            new_min_frames = new_leads["TotalFrames"].min()
            print(f"New winning strategy found: {new_min_frames} frames!")
            
            # Update the best result and prune the search space.
            best_result = min(winning_strategy["TotalFrames"].min(), best_result)
            print(f"Best strategy so far: {best_result} frames.")
            all_strategy = all_strategy.filter(pl.col("TotalFrames") < best_result)
            winning_strategy.sort("TotalFrames").head(100).write_csv("winning_strategies.csv")

        else:
            # Case 3: Continue Search. New states were generated.
            columns_to_merge = new_leads.select(["CursorXPos", "CursorYPos", "Step", pl.col("^[0-9A-F]{2}$")]).columns

            # Filter out any new paths that are already worse than existing paths to the same state.
            new_leads = (
                new_leads
                .join(all_strategy, on=columns_to_merge, how="left")
                .filter(
                    (pl.col("TotalFrames") < pl.coalesce(pl.col("TotalFrames_right"), float("inf"))) |
                    ((pl.col("TotalFrames") == pl.coalesce(pl.col("TotalFrames_right"), float("inf"))) & ~pl.col("Done"))
                )
                .select(new_leads.columns)
                .with_columns(Done=pl.lit(False))
            )

            # Add the new, valid states to the main pool.
            if len(new_leads) > 0:
                # Select the most promising of the newly generated leads to explore next.
				# Either random new lead
                if iteration % 10 == 0:
                    new_leads = new_leads.with_columns(pl.when(pl.int_range(0, pl.len()) == pl.int_range(pl.len()).sample(1)).then(True).otherwise(False).alias('NextLead'))
				# Or lowest frame count for new lead.
                else:
                    new_leads = new_leads.sort("TotalFrames").with_columns(pl.when(pl.int_range(0, pl.len()) == 0).then(True).otherwise(False).alias('NextLead'))
                
                # Merge new leads back into the main strategy pool, keeping only the best path to any given state.
                all_strategy = (
                    pl.concat([all_strategy, new_leads], how="diagonal_relaxed")
                    .sort(["NextLead", "TotalFrames", "Done"], descending=[True, False, True])
                    .group_by(["CursorXPos", "CursorYPos", "Step", pl.col("^[0-9A-F]{2}$")], maintain_order=True)
                    .first()
                )

            if not all_strategy["NextLead"].any():
                print(f"All generated paths at step {current_lead.item(0, 'Step') + 1} were already explored or suboptimal.")

    # --- Pruning and Cleanup ---
    # Periodically clean up the `all_strategy` DataFrame to save memory and speed up the search.
    
    # Prune paths that lead to known dead ends.
    if len(dead_ends) > 0:
        nr0 = len(all_strategy)
        for row in dead_ends.to_dicts():
            df = pl.DataFrame([row])
            df = df[[s.name for s in df if s.null_count() != 1 and s[0] != 15]]
            all_strategy = all_strategy.join(
                df,
                on=df.columns,
                how="anti"
            )
        nr = len(all_strategy)
        if nr0 != nr:
            print(f"Pruned {nr0 - nr} rows using dead-end cache.")

    # Prune paths that are already slower than the best complete solution found.
    all_strategy = all_strategy.filter(pl.col("TotalFrames") < best_result)

    # Optimization: Find the minimum step among all active paths and drop any completed paths
    # from earlier steps, as they are no longer needed.
    if not all_strategy.filter(pl.col("Done") == False).is_empty():
        min_step = all_strategy.filter(pl.col("Done") == False)["Step"].min()
        all_strategy = all_strategy.filter(pl.col("Step") >= min_step)
        print(f"Minimum active step is now: {min_step}")

    # --- Status Update ---
    print(f"{len(all_strategy)} paths in consideration.")
    if len(all_strategy) > 0:
        done_percentage = all_strategy['Done'].mean() * 100
        print(f"{done_percentage:.2f}% of current paths have been explored.")
    print("-" * 20 + "\n")
    iteration += 1