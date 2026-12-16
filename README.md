# Week 3: Daily Revenue Regression

A supervised machine learning project that predicts daily retail revenue using a cleaned version of the UCI Online Retail dataset. The Python script performs chronological train-test splitting, trains a scikit-learn linear regression model, evaluates its accuracy, prints the learned coefficients, and plots actual revenue against predicted revenue.

## Project Overview

The program aggregates transaction-level sales data into one total revenue value per date. It uses elapsed time from the first date as a numeric trend feature, calendar month as categorical features, and weekday as categorical features.

Cancelled transactions are excluded along with rows that have invalid invoice dates or missing line amounts.

## Repository Files

| File | Description |
| --- | --- |
| `regression.py` | Loads the dataset, prepares features, trains and evaluates the model, and creates a comparison plot |
| `cleaned_online_retail.csv` | Cleaned transaction-level Online Retail data used for daily revenue aggregation |
| `README.md` | Project setup, usage, and output documentation |

## Dataset

The source data contains online retail transactions recorded from December 1, 2010 through December 9, 2011. The cleaned CSV contains 541,909 transaction rows across 38 countries and includes the following columns:

| Column | Description |
| --- | --- |
| `InvoiceNo` | Invoice identifier |
| `StockCode` | Product identifier |
| `Description` | Product name |
| `Quantity` | Number of units in the transaction line |
| `InvoiceDate` | Date and time of the invoice |
| `UnitPrice` | Price per unit |
| `CustomerID` | Identifying customer number |
| `Country` | Customer country |
| `IsCancelled` | Indicates whether the transaction was cancelled |
| `LineAmount` | Transaction line revenue |
| `Month` | Month label derived from the invoice date |
| `Weekday` | Weekday derived from the invoice date |

## How the Model Works

1. Load `cleaned_online_retail.csv`.
2. Convert `InvoiceDate` to datetime values.
3. Remove cancelled invoices, invalid dates, and missing line amounts.
4. Sum `LineAmount` by date to calculate daily revenue.
5. Add a `DayNumber` feature that counts elapsed days.
6. Encode month and weekday with dummy variables.
7. Sort data chronologically and assign the first 80% to training and the final 20% to testing.
8. Fit a `LinearRegression` model.
9. Generate predictions for the test period.
10. Calculate R-squared, mean absolute error, and root mean squared error.

## Requirements

- Python 3.9 or later
- pandas
- NumPy
- Matplotlib
- scikit-learn

## Installation

Clone the repository and enter the project directory:

```powershell
git clone https://github.com/itsmeneel1906/Week-3-Regression.git
cd Week-3-Regression
```

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
pip install pandas numpy matplotlib scikit-learn
```

## Running the Project

From the project directory, run:

```powershell
python regression.py
```

The script opens a Matplotlib window showing actual and predicted daily revenue for the test period.

> The script resolves `cleaned_online_retail.csv` relative to its own location, so it can run from any clone path.

## Model Results and Coefficient Interpretation

The following values are the coefficients from the exact fitted 80/20 chronological split. The model uses **January** and **Friday** as the baseline month and weekday because they are the categories dropped by `pd.get_dummies(drop_first=True)`. The categories omitted by that process are therefore the baseline categories, not zero-valued coefficient rows.

| Coefficient | Trained value | Plain-English meaning |
| --- | ---: | --- |
| Intercept | 27,988.08 | Predicted baseline revenue for DayNumber 0 on a Friday in January, before all non-baseline month and weekday effects |
| DayNumber | -14.11 | Each additional day is associated with about 14.11 currency units less predicted revenue, holding month and weekday constant |
| Month_10 | 0.00 | October has no estimated difference from January in this split because the training column has no independent usable variation |
| Month_11 | 0.00 | November has no estimated difference from January in this split because the training column has no independent usable variation |
| Month_12 | 11,517.66 | December is predicted to generate about 11,517.66 more revenue than January, holding day and weekday constant |
| Month_2 | -6,593.88 | February is predicted to generate about 6,593.88 less revenue than January, holding day and weekday constant |
| Month_3 | -2,035.53 | March is predicted to generate about 2,035.53 less revenue than January, holding day and weekday constant |
| Month_4 | -2,780.67 | April is predicted to generate about 2,780.67 less revenue than January, holding day and weekday constant |
| Month_5 | 3,933.53 | May is predicted to generate about 3,933.53 more revenue than January, holding day and weekday constant |
| Month_6 | 2,326.14 | June is predicted to generate about 2,326.14 more revenue than January, holding day and weekday constant |
| Month_7 | 2,048.76 | July is predicted to generate about 2,048.76 more revenue than January, holding day and weekday constant |
| Month_8 | 2,136.54 | August is predicted to generate about 2,136.54 more revenue than January, holding day and weekday constant |
| Month_9 | 14,870.14 | September is predicted to generate about 14,870.14 more revenue than January, holding day and weekday constant |
| Weekday_Monday | 1,810.71 | A Monday is predicted to generate about 1,810.71 more revenue than a Friday, holding day and month constant |
| Weekday_Sunday | -14,156.56 | A Sunday is predicted to generate about 14,156.56 less revenue than a Friday, holding day and month constant |
| Weekday_Thursday | 8,752.33 | A Thursday is predicted to generate about 8,752.33 more revenue than a Friday, holding day and month constant |
| Weekday_Tuesday | 11,244.24 | A Tuesday is predicted to generate about 11,244.24 more revenue than a Friday, holding day and month constant |
| Weekday_Wednesday | 1,268.13 | A Wednesday is predicted to generate about 1,268.13 more revenue than a Friday, holding day and month constant |

The fitted model produced:

```text
R2 Score: -0.936
MAE: 28623.81
RMSE: 37325.38
```

The negative R-squared indicates that this simple linear model performs worse on the chronological test period than a baseline that predicts the test-period mean revenue every day. The month coefficients are relative effects compared with the January baseline, not independent causal estimates. They can be affected by the strong relationship between month and elapsed day.

## Evaluation Metrics

- **R-squared (R2)**: measures how much variance in daily revenue is explained by the model.
- **Mean Absolute Error (MAE)**: average absolute difference between actual and predicted revenue.
- **Root Mean Squared Error (RMSE)**: square root of the average squared prediction error.

For MAE and RMSE, lower values indicate better predictions.

## Interpretation

The chart is useful for checking whether the model tracks revenue trends or misses seasonal and weekday patterns. Linear regression is a baseline model here, so results may be limited by:

- seasonal revenue spikes
- unusual or highly variable sales days
- a linear assumption about time
- no information beyond date, month, and weekday

More advanced models could add lag features, holiday indicators, rolling averages, or external marketing and inventory data.

## License

This repository does not currently include a license file. All rights remain with the repository owner unless a license is added.
