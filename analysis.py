
import pandas as pd

# Load our SPY historical trading data
df = pd.read_csv("SPY_October_2026 (1).csv")

# Display the first five rows
print("FIRST FIVE ROWS:")
print(df.head())

# Show available columns
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Check how many rows and columns we have
print("\nDATASET SHAPE:")
print(df.shape)

# Check for missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())


# Convert timestamps to New York time
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York")

# Sort data chronologically
df = df.sort_values("timestamp")

# Identify each trading day
df["date"] = df["timestamp"].dt.date

# Calculate the absolute 15-minute future return
df["future_close"] = df.groupby("date")["close"].shift(-15)

df["future_abs_return"] = (
    (df["future_close"] / df["close"] - 1).abs()
)

print("\nFUTURE 15-MINUTE RETURNS:")
print(df[["timestamp", "close", "future_abs_return"]].head(10))

# Find the timestamp 15 rows later
df["future_timestamp"] = df.groupby("date")["timestamp"].shift(-15)

# Calculate the time difference
df["time_difference"] = (
    df["future_timestamp"] - df["timestamp"]
)

# Keep only valid 15-minute observations
clean_df = df[
    df["time_difference"] == pd.Timedelta(minutes=15)
].copy()

print("Clean observations:", len(clean_df))

# Identify time of day
clean_df["time"] = clean_df["timestamp"].dt.strftime("%H:%M")

# Morning: 9:30 AM to 10:29 AM
morning_df = clean_df[
    (clean_df["time"] >= "09:30") &
    (clean_df["time"] < "10:30")
].copy()

# Midday: 12:00 PM to 12:59 PM
midday_df = clean_df[
    (clean_df["time"] >= "12:00") &
    (clean_df["time"] < "13:00")
].copy()

print("\nMORNING OBSERVATIONS:")
print(len(morning_df))

print("\nMIDDAY OBSERVATIONS:")
print(len(midday_df))

print("\nAVERAGE FUTURE PRICE MOVEMENT:")
print("Morning:", morning_df["future_abs_return"].mean() * 100, "%")
print("Midday:", midday_df["future_abs_return"].mean() * 100, "%")

df["time"] = df["timestamp"].dt.strftime("%H:%M")

# Calculate typical volume from previous trading days
df["typical_volume"] = df.groupby("time")["volume"].transform(
    lambda x: x.shift(1).expanding(min_periods=5).median()
)

# Divide actual volume by typical volume
df["abnormal_volume"] = (
    df["volume"] / df["typical_volume"].replace(0, float("nan"))
)

print("\nABNORMAL VOLUME:")
print(df[[
    "timestamp",
    "volume",
    "typical_volume",
    "abnormal_volume"
]].dropna().head(10))

print("\nABNORMAL VOLUME SUMMARY:")
print(df["abnormal_volume"].describe())

df["minute_return"] = df.groupby("date")["close"].pct_change()

# Identify gaps between observations
df["previous_gap"] = df.groupby("date")["timestamp"].diff()

# Exclude returns that are not exactly one minute apart
df.loc[
    df["previous_gap"] != pd.Timedelta(minutes=1),
    "minute_return"
] = float("nan")

# Calculate standard deviation of the last 15 returns
df["trailing_volatility"] = df.groupby("date")[
    "minute_return"
].transform(
    lambda x: x.rolling(window=15, min_periods=15).std()
)

print("\nTRAILING VOLATILITY:")
print(df[[
    "timestamp",
    "minute_return",
    "trailing_volatility"
]].dropna().head(10))

print("\nTRAILING VOLATILITY SUMMARY:")
print(df["trailing_volatility"].describe())
# Create final research dataset

research_df = df[
    df["time_difference"] == pd.Timedelta(minutes=15)
].copy()

# Keep observations with all required variables
research_df = research_df.dropna(subset=[
    "abnormal_volume",
    "trailing_volatility",
    "future_abs_return"
])

# Separate morning and midday observations
morning_df = research_df[
    (research_df["time"] >= "09:30") &
    (research_df["time"] < "10:30")
].copy()

midday_df = research_df[
    (research_df["time"] >= "12:00") &
    (research_df["time"] < "13:00")
].copy()

print("\nFINAL RESEARCH DATASET:")
print("Morning observations:", len(morning_df))
print("Midday observations:", len(midday_df))
print("Total observations:", len(morning_df) + len(midday_df))

print("\nMORNING SUMMARY:")
print(morning_df[[
    "abnormal_volume",
    "trailing_volatility",
    "future_abs_return"
]].describe())

print("\nMIDDAY SUMMARY:")
print(midday_df[[
    "abnormal_volume",
    "trailing_volatility",
    "future_abs_return"
]].describe())

# SPEARMAN CORRELATION ANALYSIS

from scipy.stats import spearmanr

# Morning correlation
morning_corr, morning_p = spearmanr(
    morning_df["abnormal_volume"],
    morning_df["future_abs_return"]
)

# Midday correlation
midday_corr, midday_p = spearmanr(
    midday_df["abnormal_volume"],
    midday_df["future_abs_return"]
)

# Calculate the difference
corr_difference = morning_corr - midday_corr

# Display results
print("\nSPEARMAN CORRELATION RESULTS:")

print("\nMORNING:")
print("Correlation:", morning_corr)
print("Nominal p-value:", morning_p)

print("\nMIDDAY:")
print("Correlation:", midday_corr)
print("Nominal p-value:", midday_p)

print("\nCORRELATION DIFFERENCE:")
print(corr_difference)
# REGRESSION DATASET PREPARATION

# Create morning indicator
morning_df["morning"] = 1
midday_df["morning"] = 0

# Combine morning and midday observations
regression_df = pd.concat(
    [morning_df, midday_df],
    ignore_index=True
)

# Sort chronologically
regression_df = regression_df.sort_values("timestamp")

# Create interaction term
regression_df["volume_morning"] = (
    regression_df["abnormal_volume"] *
    regression_df["morning"]
)

# Display regression dataset
print("\nREGRESSION DATASET:")

print(regression_df[
    [
        "timestamp",
        "abnormal_volume",
        "morning",
        "volume_morning",
        "trailing_volatility",
        "future_abs_return"
    ]
].head(10))

print("\nREGRESSION OBSERVATIONS:")
print(len(regression_df))

print("\nMORNING INDICATOR COUNTS:")
print(regression_df["morning"].value_counts())

print("\nINTERACTION TERM VERIFICATION:")

print(regression_df.groupby("morning")[
    "volume_morning"
].describe())

assert (
    regression_df["volume_morning"] ==
    regression_df["abnormal_volume"] *
    regression_df["morning"]
).all()

# MULTIPLE LINEAR REGRESSION

import statsmodels.api as sm

# Independent variables
X = regression_df[
    [
        "abnormal_volume",
        "morning",
        "volume_morning",
        "trailing_volatility"
    ]
]

# Dependent variable
y = regression_df["future_abs_return"]

# Add intercept
X = sm.add_constant(X)

# Fit regression with day-clustered standard errors
model = sm.OLS(y, X).fit(
    cov_type="cluster",
    cov_kwds={"groups": regression_df["date"]},
    use_t=True
)

print("\nMULTIPLE LINEAR REGRESSION RESULTS:")
print(model.summary())

# Calculate separate volume slopes
midday_slope = model.params["abnormal_volume"]

morning_slope = (
    model.params["abnormal_volume"] +
    model.params["volume_morning"]
)

print("\nVOLUME SLOPE COMPARISON:")
print("Midday slope:", midday_slope)
print("Morning slope:", morning_slope)
print("Slope difference:", morning_slope - midday_slope)

print("\nNUMBER OF TRADING DAYS:")
print(regression_df["date"].nunique())
# MORNING SLOPE HYPOTHESIS TEST

morning_test = model.t_test(
    "abnormal_volume + volume_morning = 0"
)

print("\nMORNING SLOPE HYPOTHESIS TEST:")
print(morning_test)
# CONDITION NUMBER DIAGNOSTIC

X_scaled = X.drop(columns=["const"]).copy()

X_scaled = (
    X_scaled - X_scaled.mean()
) / X_scaled.std()

X_scaled = sm.add_constant(X_scaled)

scaled_model = sm.OLS(y, X_scaled).fit(
    cov_type="cluster",
    cov_kwds={"groups": regression_df["date"]},
    use_t=True
)

print("\nCONDITION NUMBER DIAGNOSTIC:")

print("Original condition number:",
      model.condition_number)

print("Standardized condition number:",
      scaled_model.condition_number)

print("Original R-squared:",
      model.rsquared)

print("Standardized R-squared:",
      scaled_model.rsquared)
# MULTICOLLINEARITY DIAGNOSTIC

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

vif_df = pd.DataFrame()

vif_df["Variable"] = X.columns

vif_df["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print("\nMULTICOLLINEARITY DIAGNOSTIC:")

print(vif_df[vif_df["Variable"] != "const"])

# ROBUSTNESS TEST 1: EXACT TIMESTAMP MATCHING

exact_df = df.copy()

# Verify that timestamps are unique
assert exact_df["timestamp"].is_unique

# Calculate the exact target timestamp
exact_df["target_timestamp"] = (
    exact_df["timestamp"] + pd.Timedelta(minutes=15)
)

# Create a timestamp-to-price lookup
price_lookup = exact_df.set_index("timestamp")["close"]

# Find the closing price exactly 15 minutes later
exact_df["exact_future_close"] = (
    exact_df["target_timestamp"].map(price_lookup)
)

# Prevent matching across trading days
exact_df.loc[
    exact_df["target_timestamp"].dt.date != exact_df["date"],
    "exact_future_close"
] = float("nan")

# Calculate exact future absolute returns
exact_df["exact_future_abs_return"] = (
    exact_df["exact_future_close"] / exact_df["close"] - 1
).abs()

print("\nEXACT TIMESTAMP MATCHING:")

print("Original valid observations:",
      len(clean_df))

print("Exact matching observations:",
      exact_df["exact_future_abs_return"].notna().sum())

print("Additional observations recovered:",
      exact_df["exact_future_abs_return"].notna().sum()
      - len(clean_df))
# ROBUSTNESS TEST 1: EXACT MATCHING REGRESSION

exact_research_df = exact_df.dropna(
    subset=[
        "abnormal_volume",
        "trailing_volatility",
        "exact_future_abs_return"
    ]
).copy()

# Select morning and midday periods

exact_morning = exact_research_df[
    (exact_research_df["time"] >= "09:30") &
    (exact_research_df["time"] < "10:30")
].copy()

exact_midday = exact_research_df[
    (exact_research_df["time"] >= "12:00") &
    (exact_research_df["time"] < "13:00")
].copy()

exact_morning["morning"] = 1
exact_midday["morning"] = 0

exact_regression_df = pd.concat(
    [exact_morning, exact_midday],
    ignore_index=True
).sort_values("timestamp")

exact_regression_df["volume_morning"] = (
    exact_regression_df["abnormal_volume"] *
    exact_regression_df["morning"]
)

# Run regression

predictors = [
    "abnormal_volume",
    "morning",
    "volume_morning",
    "trailing_volatility"
]

X_exact = sm.add_constant(
    exact_regression_df[predictors]
)

y_exact = exact_regression_df["exact_future_abs_return"]

exact_model = sm.OLS(y_exact, X_exact).fit(
    cov_type="cluster",
    cov_kwds={"groups": exact_regression_df["date"]},
    use_t=True
)
# ROBUSTNESS TEST 2: NONOVERLAPPING RETURNS

nonoverlap_df = exact_regression_df[
    exact_regression_df["timestamp"].dt.minute % 15 == 0
].copy()

# Run the same regression on nonoverlapping returns

X_nonoverlap = sm.add_constant(
    nonoverlap_df[predictors]
)

y_nonoverlap = nonoverlap_df["exact_future_abs_return"]

nonoverlap_model = sm.OLS(
    y_nonoverlap, X_nonoverlap
).fit(
    cov_type="cluster",
    cov_kwds={"groups": nonoverlap_df["date"]},
    use_t=True
)
# FINAL ROBUSTNESS COMPARISON

results = []

for name, fitted_model in [
    ("Original", model),
    ("Exact Matching", exact_model),
    ("Nonoverlapping", nonoverlap_model)
]:

    ci = fitted_model.conf_int().loc["volume_morning"]

    results.append({
        "Model": name,
        "Observations": int(fitted_model.nobs),
        "Midday Slope":
            fitted_model.params["abnormal_volume"],
        "Morning Slope":
            fitted_model.params["abnormal_volume"] +
            fitted_model.params["volume_morning"],
        "Interaction":
            fitted_model.params["volume_morning"],
        "P-value":
            fitted_model.pvalues["volume_morning"],
        "CI Lower": ci.iloc[0],
        "CI Upper": ci.iloc[1],
        "R-squared": fitted_model.rsquared
    })

robustness_results = pd.DataFrame(results)

print("\nFINAL ROBUSTNESS COMPARISON:")
print(robustness_results.to_string(index=False))

print("\nNONOVERLAPPING SAMPLE:")
print(nonoverlap_df["morning"].value_counts())

print("\nNONOVERLAPPING TRADING DAYS:")
print(nonoverlap_df["date"].nunique())
# FINAL RESEARCH VISUALIZATIONS

import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

# FIGURE 1: DISTRIBUTION OF PRICE MOVEMENTS

fig, ax = plt.subplots(figsize=(8, 6))

ax.boxplot([
    morning_df["future_abs_return"] * 100,
    midday_df["future_abs_return"] * 100
])

ax.set_xticks([1, 2])
ax.set_xticklabels(["Morning", "Midday"])
ax.set_ylabel("Absolute 15-minute return (%)")
ax.set_title("SPY Price Movements by Trading Period")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig("figures/return_distribution.png", dpi=300)
plt.close(fig)


# FIGURE 2: ABNORMAL VOLUME AND FUTURE RETURNS

fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    morning_df["abnormal_volume"],
    morning_df["future_abs_return"] * 100,
    alpha=0.35,
    s=15,
    label="Morning"
)

ax.scatter(
    midday_df["abnormal_volume"],
    midday_df["future_abs_return"] * 100,
    alpha=0.35,
    s=15,
    label="Midday"
)

ax.set_xlabel("Abnormal volume (multiple of typical volume)")
ax.set_ylabel("Absolute 15-minute return (%)")
ax.set_title("Abnormal Volume and Subsequent Price Movements")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig("figures/volume_returns.png", dpi=300)
plt.close(fig)


# FIGURE 3: ROBUSTNESS COEFFICIENT COMPARISON

fig, ax = plt.subplots(figsize=(9, 5))

coefficients = robustness_results["Interaction"] * 100
lower = robustness_results["CI Lower"] * 100
upper = robustness_results["CI Upper"] * 100

ax.errorbar(
    coefficients,
    robustness_results["Model"],
    xerr=[
        coefficients - lower,
        upper - coefficients
    ],
    fmt="o",
    capsize=5
)

ax.axvline(0, linestyle="--", alpha=0.6)
ax.set_xlabel("Interaction coefficient (percentage points)")
ax.set_title("Robustness of the Morning Volume Effect")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig("figures/robustness_comparison.png", dpi=300)
plt.close(fig)

print("\nALL THREE FIGURES SUCCESSFULLY SAVED.")
