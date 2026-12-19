# House Price Prediction: Data Mining Project

## Objective

Predict the sale price (`SalePrice`, in dollars) of houses in Ames from their characteristics, and compare three regression models.

## Dataset

The data comes from the Kaggle competition *House Prices: Advanced Regression Techniques*.

| File | Content |
|---|---|
| `train.csv` | 1,460 houses, 81 columns, including `SalePrice` |
| `test.csv` | 1,459 houses, 80 columns, without `SalePrice` |
| `data_description.txt` | Meaning of each column and its values |

## Setup

The project needs Python 3.12 or later. Dependencies are listed in `pyproject.toml`.

```bash
uv sync
```

Place `train.csv` and `test.csv` in a `data/` folder, then run the notebook from top to bottom.

## Part 1: Exploration

- Loading the data and checking column types (43 text and 38 numeric columns).
- Descriptive statistics for numeric and text columns.
- Duplicate check: no duplicated rows.
- Scatter plots and boxplots of the features against the price.
- Correlation heatmap. `OverallQual` and `GrLivArea` are the features most linked to the price.

## Part 2: Preprocessing

### Outliers

- Two houses (Ids 524 and 1299) with a very large living area and a very low price are removed, leaving 1,458 rows.
- `LotArea`, `TotalBsmtSF`, `GrLivArea` and `LotFrontage` are capped at their 1st and 99th percentiles.

### Missing values

| Situation | Treatment |
|---|---|
| The house does not have the feature (alley, fence, fireplace, garage, basement) | Label `No` or `NoBsmt` |
| No masonry veneer | `MasVnrType` = `No`, `MasVnrArea` = 0 |
| `LotFrontage` is unknown | Predicted with a Random Forest |
| `Electrical`, one value missing | Most frequent category |
| Remaining gaps | Mean or most frequent value, inside the pipeline |

For `LotFrontage`, the Random Forest had a mean absolute error of 9.12 ft in validation, against 11.70 ft for the neighborhood median.

### Feature selection

| Columns removed | Reason |
|---|---|
| `PoolQC`, `MiscFeature` | Almost empty |
| `Utilities`, `Street` | Almost constant |
| `Alley`, `Fence`, `GarageCond`, `BsmtFinType2` | One value dominates |
| `GarageYrBlt` | Correlated with `YearBuilt` |
| `GarageArea` | Correlated with `GarageCars` |
| `Id` (training set) | Identifier only |

### Feature engineering and dimension reduction

| New feature | Built from |
|---|---|
| `houseage` | `YrSold - YearBuilt` |
| `houseremodelage` | `YrSold - YearRemodAdd` |
| `totalsf` | First floor, second floor and finished basement areas |
| `totalarea` | `GrLivArea + TotalBsmtSF` |
| `totalbaths` | All bathrooms, a half bath counting 0.5 |
| `totalporchsf` | Porch and deck areas |

The original columns used to build these features are then removed.

### Encoding, scaling and split

- **Ordered categories** (quality and condition scales): ordinal encoding, from worst to best.
- **Unordered categories** (`Neighborhood`, `MSZoning`, etc.): one-hot encoding.
- **Numeric columns:** standardization.
- **Target:** `log1p(SalePrice)`, to reduce the skew of the prices.
- **Split:** 80% for training and 20% for testing (`random_state=42`). The encoding and scaling pipeline is fitted on the training part only.

## Part 3: Models and results

| Model | Settings |
|---|---|
| Linear Regression | Default, used as the baseline |
| Random Forest | Grid search with 5-fold cross-validation |
| XGBoost | Grid search with 5-fold cross-validation |

### Results on the test part

| Model | MSE (log) | MAE (log) | R² | MAE ($) |
|---|---|---|---|---|
| Linear Regression | 0.0170 | 0.0886 | 0.8989 | 15,129 |
| Random Forest | 0.0186 | 0.0911 | 0.8899 | 15,423 |
| **XGBoost** | **0.0131** | **0.0789** | **0.9222** | **13,541** |

Cross-validation RMSE (log scale) is 0.1183 for XGBoost and 0.1362 for Random Forest.
Kaggile Score : 0.13323
## Conclusion

XGBoost performs best on all the measures. It explains about 92% of the variation in the log prices, with an average error of about $13,500. Linear Regression comes second, slightly ahead of Random Forest, which suggests that much of the relationship between the prepared features and the log price is close to linear.
