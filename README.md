# mfams-volume-personalproject


# SPY Intraday Volume and Volatility Analysis

Independent Research Project | MFAMS | Fall 2026  
Giulianna Osorio

## Table of Contents

- [About](#about)
- [Key Findings](#key-findings)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Robustness Testing](#robustness-testing)
- [Visualizations](#visualizations)
- [Quickstart](#quickstart)
- [Limitations](#limitations)

## About

Does unusually high trading volume predict larger 15-minute price movements in SPY during the morning than during midday?

The motivation behind this project is that the market opening is often influenced by overnight news, accumulated information, and increased trading activity.

Using Python and statistical analysis, this project investigates whether abnormal trading volume provides more information about future price movements during the morning session, even after accounting for recent volatility.

## Key Findings

| Trading Session | Observations | Spearman Correlation |
|---|---:|---:|
| Morning | 765 | 0.155 |
| Midday | 926 | 0.012 |

- Morning volume has a weak positive relationship with subsequent price movements.
- Midday volume shows almost no monotonic relationship.
- These descriptive results are consistent with the initial hypothesis.
- Regression and robustness tests examine whether this relationship persists under additional controls and alternative sampling methods.

## Dataset

The project uses one-minute historical SPY trading data from October 2026.

| Metric | Value |
|---|---:|
| Original observations | 8,569 |
| Valid 15-minute forward observations | 8,080 |
| Final research sample | 1,691 |

Trading sessions:

- Morning: 9:30 AM to 10:30 AM ET
- Midday: 12:00 PM to 1:00 PM ET

Timestamps were converted to Eastern Time, and observations without valid forward-return intervals or required features were excluded.

## Methodology

### Forward Absolute Returns

Measures how much the price moves over the next 15 minutes, regardless of direction.

`Forward Return = abs(Future Price / Current Price - 1)`

### Abnormal Volume

Compares current trading volume with historical median volume at the same time of day.

`Abnormal Volume = Current Volume / Historical Median Volume`

Only previous observations are used to prevent look-ahead bias.

### Trailing Volatility

Measures recent price fluctuations using the rolling standard deviation of the previous 15 one-minute returns.

### Spearman Correlation

Measures the relationship between abnormal volume and future absolute returns separately for each trading session.

### Multiple Linear Regression

The regression controls for recent volatility and includes an interaction term to compare morning and midday volume sensitivity.

`Return = b0 + b1(Volume) + b2(Morning) + b3(Volume * Morning) + b4(Volatility) + error`

- Midday volume effect: b1
- Morning volume effect: b1 + b3
- Difference between sessions: b3

Standard errors are clustered by trading day to account for dependence between observations.

Variance Inflation Factors and condition numbers are also calculated to assess model stability.

## Robustness Testing

Two additional tests evaluate the sensitivity of the original regression.

| Test | Purpose |
|---|---|
| Exact timestamp matching | Accounts for missing minute-level observations. |
| Nonoverlapping returns | Reduces dependence between consecutive forward returns. |

The original and alternative models are compared using regression coefficients, p-values, confidence intervals, and R-squared.

## Visualizations

### Return Distribution

![Return Distribution](figures/return_distribution.png)

Compares the magnitude and distribution of price movements across trading sessions.

### Volume and Future Returns

![Volume and Returns](figures/volume_returns.png)

Illustrates the relationship between abnormal trading volume and subsequent price movements.

### Robustness Comparison

![Robustness Comparison](figures/robustness_comparison.png)

Compares interaction coefficients and confidence intervals across the three regression specifications.

## Quickstart

Install the required Python libraries:

    pip install pandas scipy statsmodels matplotlib

Place the original dataset in the project directory with the filename:

    SPY_October_2026 (1).csv

Run the analysis:

    python analysis.py

The script generates statistical results, regression diagnostics, robustness comparisons, and visualizations.

## Repository Structure

    mfams-volume-personalproject/
        README.md
        analysis.py
        figures/
            return_distribution.png
            volume_returns.png
            robustness_comparison.png

## Limitations

- The dataset covers only one month of trading.
- Economic announcements are not explicitly controlled for.
- The number of trading-day clusters is limited.
- Statistical association does not establish causation.
- Out-of-sample predictive performance has not been evaluated.

## Conclusion

Abnormal trading volume shows a stronger descriptive relationship with future price movements during the morning than during midday.

However, the relationship remains relatively weak. Further research using longer historical periods and out-of-sample testing would help determine its practical predictive value.

