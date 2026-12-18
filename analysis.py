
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
