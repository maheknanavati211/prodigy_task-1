"""
Task 1 - Prodigy InfoTech Data Science Internship
Step 2: Data Visualization

Produces:
  1. Bar chart  -> Top 15 most populous countries (categorical variable: country)
  2. Histogram  -> Distribution of population across all 212 countries (continuous variable)
  3. Log-scale histogram -> Same distribution, log10 scale (population spans orders of magnitude)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

df = pd.read_csv("data/population_2017_clean.csv")

# ----------------------------------------------------------------------
# Chart 1: Bar chart - Top 15 most populous countries (categorical view)
# ----------------------------------------------------------------------
top15 = df.head(15).copy()
top15["population_millions"] = top15["population"] / 1e6

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(top15["country"][::-1], top15["population_millions"][::-1],
                color=sns.color_palette("viridis", 15))

ax.set_xlabel("Population (millions)", fontsize=12)
ax.set_title("Top 15 Most Populous Countries (2017)", fontsize=15, fontweight="bold", pad=15)
ax.bar_label(ax.containers[0], fmt="%.0f", padding=4, fontsize=9)

plt.tight_layout()
plt.savefig("images/01_bar_top15_countries.png", bbox_inches="tight")
plt.close()
print("Saved images/01_bar_top15_countries.png")

# ----------------------------------------------------------------------
# Chart 2: Histogram - distribution of population (continuous variable)
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(df["population"] / 1e6, bins=30, kde=True, color="#4C72B0", ax=ax)
ax.set_xlabel("Population (millions)", fontsize=12)
ax.set_ylabel("Number of countries", fontsize=12)
ax.set_title("Distribution of Country Population Sizes (2017)", fontsize=15, fontweight="bold", pad=15)

plt.tight_layout()
plt.savefig("images/02_histogram_population_linear.png", bbox_inches="tight")
plt.close()
print("Saved images/02_histogram_population_linear.png")

# ----------------------------------------------------------------------
# Chart 3: Histogram on log scale - most countries are small, a few huge,
# so a log10 transform reveals the true shape of the distribution
# ----------------------------------------------------------------------
df["log_population"] = np.log10(df["population"])

fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(df["log_population"], bins=25, kde=True, color="#DD8452", ax=ax)
ax.set_xlabel("Population (log10 scale)", fontsize=12)
ax.set_ylabel("Number of countries", fontsize=12)
ax.set_title("Distribution of Country Population Sizes — Log Scale (2017)",
             fontsize=15, fontweight="bold", pad=15)

# Add readable tick labels showing actual population values
tick_vals = [4, 5, 6, 7, 8, 9]
ax.set_xticks(tick_vals)
ax.set_xticklabels([f"{10**v:,.0f}" for v in tick_vals], rotation=20)

plt.tight_layout()
plt.savefig("images/03_histogram_population_log.png", bbox_inches="tight")
plt.close()
print("Saved images/03_histogram_population_log.png")

# ----------------------------------------------------------------------
# Chart 4: Bonus - Bottom 15 least populous countries, for contrast
# ----------------------------------------------------------------------
bottom15 = df.tail(15).copy()
bottom15["population_thousands"] = bottom15["population"] / 1e3

fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(bottom15["country"][::-1], bottom15["population_thousands"][::-1],
        color=sns.color_palette("rocket", 15))
ax.set_xlabel("Population (thousands)", fontsize=12)
ax.set_title("15 Least Populous Countries (2017)", fontsize=15, fontweight="bold", pad=15)
ax.bar_label(ax.containers[0], fmt="%.0f", padding=4, fontsize=9)

plt.tight_layout()
plt.savefig("images/04_bar_bottom15_countries.png", bbox_inches="tight")
plt.close()
print("Saved images/04_bar_bottom15_countries.png")

# ----------------------------------------------------------------------
# Summary statistics
# ----------------------------------------------------------------------
print("\n--- Summary Statistics (Population, 2017) ---")
print(df["population"].describe().apply(lambda x: f"{x:,.0f}"))
