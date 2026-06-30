"""
Task 1 - Prodigy InfoTech Data Science Internship
Step 1: Data Cleaning & Preparation

Dataset: World Bank "Population, total" indicator (SP.POP.TOTL)
Source data file: data/world_population_raw.csv
"""

import pandas as pd

# ----------------------------------------------------------------------
# 1. Load raw data
# ----------------------------------------------------------------------
# The World Bank export has 2 metadata rows above the real header row.
raw = pd.read_csv("data/world_population_raw.csv", skiprows=2)

print("Raw shape:", raw.shape)
print("Columns sample:", raw.columns.tolist()[:8], "...")

# ----------------------------------------------------------------------
# 2. Identify year columns and pick the most recent year with
#    near-complete data (2017 in this snapshot)
# ----------------------------------------------------------------------
year_cols = [c for c in raw.columns if c.isdigit()]
LATEST_YEAR = "2017"

# ----------------------------------------------------------------------
# 3. Aggregate / region codes to exclude so we keep only real countries
#    (World Bank mixes in regions like "World", "OECD members",
#    income-level groupings, etc. under the same indicator)
# ----------------------------------------------------------------------
non_country_codes = {
    "ARB", "CSS", "CEB", "EAR", "EAS", "EAP", "TEA", "EMU", "ECS", "ECA",
    "TEC", "EUU", "FCS", "HPC", "HIC", "IBD", "IBT", "IDB", "IDX", "IDA",
    "LTE", "LCN", "LAC", "TLA", "LDC", "LMY", "LIC", "LMC", "MEA", "MNA",
    "TMN", "MIC", "NAC", "OED", "OSS", "PSS", "PST", "PRE", "SST", "SAS",
    "TSA", "SSF", "SSA", "TSS", "UMC", "WLD", "INX", "XKX_DUP"
}

countries = raw[~raw["Country Code"].isin(non_country_codes)].copy()

# ----------------------------------------------------------------------
# 4. Build a clean, analysis-ready dataframe: one row per country with
#    its latest available population figure
# ----------------------------------------------------------------------
clean = countries[["Country Name", "Country Code", LATEST_YEAR]].copy()
clean.columns = ["country", "country_code", "population"]

# Drop rows with no population value at all
clean = clean.dropna(subset=["population"])

# Ensure numeric type, drop impossible/zero values
clean["population"] = pd.to_numeric(clean["population"], errors="coerce")
clean = clean[clean["population"] > 0]

# Remove exact duplicate countries if any
clean = clean.drop_duplicates(subset=["country_code"])

clean = clean.sort_values("population", ascending=False).reset_index(drop=True)

print("\nCleaned shape:", clean.shape)
print(clean.head(10))

# ----------------------------------------------------------------------
# 5. Save cleaned dataset
# ----------------------------------------------------------------------
clean.to_csv("data/population_2017_clean.csv", index=False)
print("\nSaved cleaned dataset -> data/population_2017_clean.csv")

# Also build a long-format (country, year, population) version for
# any time-series style follow-up analysis
long_df = countries.melt(
    id_vars=["Country Name", "Country Code"],
    value_vars=year_cols,
    var_name="year",
    value_name="population",
)
long_df.columns = ["country", "country_code", "year", "population"]
long_df["year"] = long_df["year"].astype(int)
long_df = long_df.dropna(subset=["population"])
long_df.to_csv("data/population_long_clean.csv", index=False)
print("Saved long-format dataset -> data/population_long_clean.csv")
