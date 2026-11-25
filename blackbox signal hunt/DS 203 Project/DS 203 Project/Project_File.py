import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


Ser_ID = ['CPIAUCSL', 'T10Y2Y', 'UNRATE', 'INDPRO', 'FEDFUNDS','PAYEMS', 'PPIACO', 'HOUST', 'DCOILWTICO', 'M2SL', 'UMCSENT']
D_ser = {'T10Y2Y', 'DCOILWTICO'}

frames = {}
raw_info = []
for x in Ser_ID:
    s = pd.read_csv(f'Datasets\\{x}.csv')
    s.columns = ['date', x]
    s['date'] = pd.to_datetime(s['date'])
    s[x] = pd.to_numeric(s[x], errors='coerce')
    freq = 'Daily' if x in D_ser else 'Monthly'
    raw_info.append({'Series': x,'Freq': freq,'Start': s['date'].min().date(),'End': s['date'].max().date(),'Rows': len(s),'Missing': int(s[x].isna().sum())})
    s = s.set_index('date')
    if x in D_ser:
        s = s.resample('MS').mean()
    frames[x] = s

print("Raw Series Overview:")
print(pd.DataFrame(raw_info).to_string(index=False))

df = pd.concat(frames.values(), axis=1)
common_start = max(s.dropna().index.min() for s in frames.values())
common_end = min(s.dropna().index.max() for s in frames.values())
df = df.loc[common_start:common_end].copy()

print(f"\nCommon Period: {df.index.min().date()} to {df.index.max().date()}")
print(f"Dimensions: {df.shape}")
print("\nData Types:\n", df.dtypes)
print("\nMissing Values in Common Period:\n", df.isna().sum())
print("\nSummary Statistics:\n", df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3))

df['inflation'] = 100 * (df['CPIAUCSL'] / df['CPIAUCSL'].shift(12) - 1)
df['d_unrate'] = df['UNRATE'] - df['UNRATE'].shift(1)

growth_cols = ['INDPRO', 'PAYEMS', 'PPIACO', 'DCOILWTICO', 'M2SL', 'HOUST']
for col in growth_cols:
    df[f'{col}_yoy'] = 100 * (df[col] / df[col].shift(12) - 1)

horizons = [1, 3, 6, 12]
for n in horizons:
    df[f'target_{n}m'] = df['inflation'].shift(-n)

feature_cols = [
    'inflation', 'T10Y2Y', 'UNRATE', 'd_unrate', 'FEDFUNDS', 'UMCSENT',
    'INDPRO_yoy', 'PAYEMS_yoy', 'PPIACO_yoy', 'DCOILWTICO_yoy', 'M2SL_yoy', 'HOUST_yoy'
]

eda_df = df[feature_cols].dropna()

# 3. Exploratory Data Analysis
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(df.index, df['inflation'], color='navy', lw=1.5, label='YoY Inflation (%)')
ax.axhline(0, color='black', ls='--', lw=0.8, label='Deflation (0%)')
ax.axhline(2, color='green', ls=':', lw=1.0, label='2% Target')
ax.axhline(5, color='red', ls=':', lw=1.0, label='High Inflation (5%)')
ax.set_title('U.S. Year-over-Year Inflation Rate (CPIAUCSL)')
ax.set_ylabel('Inflation (%)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

infl_change = df['inflation'].diff().abs()
print("\nInflation Regimes:")
print(f"Min: {df['inflation'].min():.2f}% ({df['inflation'].idxmin().date()})")
print(f"Max: {df['inflation'].max():.2f}% ({df['inflation'].idxmax().date()})")
print(f"Deflation months (<0%): {int((df['inflation'] < 0).sum())}")
print(f"High inflation months (>5%): {int((df['inflation'] > 5).sum())}")
print("Largest 1-month inflation shifts:\n", infl_change.nlargest(5).round(2))

dist_stats = pd.DataFrame({
    'Min': eda_df.min(),
    'Max': eda_df.max(),
    'Std': eda_df.std(),
    'Skew': eda_df.skew(),
    'Outliers_IQR': [
        int(((eda_df[c] < (eda_df[c].quantile(0.25) - 1.5 * (eda_df[c].quantile(0.75) - eda_df[c].quantile(0.25)))) |
             (eda_df[c] > (eda_df[c].quantile(0.75) + 1.5 * (eda_df[c].quantile(0.75) - eda_df[c].quantile(0.25))))).sum())
        for c in feature_cols
    ]
})
print("\nFeature Distribution Summary:\n", dist_stats.round(3))

eda_df.hist(bins=25, figsize=(13, 8), edgecolor='black')
plt.suptitle('Feature Distributions', y=1.02)
plt.tight_layout()
plt.show()

contemp_corr = df[feature_cols].corr()['inflation'].drop('inflation').sort_values()
print("\nContemporaneous Correlations with Inflation:\n", contemp_corr.round(3))

fig, ax = plt.subplots(figsize=(8, 4.5))
contemp_corr.plot(kind='barh', ax=ax, color='steelblue')
ax.axvline(0, color='black', lw=0.8)
ax.set_title('Contemporaneous Correlation with Current Inflation')
ax.set_xlabel('Pearson Correlation')
plt.tight_layout()
plt.show()

lead_lag = pd.DataFrame({
    f't+{n}': df[feature_cols].apply(lambda x: x.corr(df[f'target_{n}m']))
    for n in horizons
})
print("\nLead-Lag Correlations:\n", lead_lag.round(3))

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(lead_lag.values, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(horizons)))
ax.set_xticklabels([f't+{n}' for n in horizons])
ax.set_yticks(range(len(feature_cols)))
ax.set_yticklabels(feature_cols)
for i in range(len(feature_cols)):
    for j in range(len(horizons)):
        ax.text(j, i, f"{lead_lag.iloc[i, j]:.2f}", ha='center', va='center', fontsize=8)
plt.colorbar(im, ax=ax)
ax.set_title('Lead-Lag Correlations (Feature at t vs Inflation at t+n)')
plt.tight_layout()
plt.show()

# 4. Modeling & Chronological Evaluation (In-Scope Models Only)
model_df = df.iloc[12:].copy()

model_configs = {
    'LinearRegression': [None],
    'Ridge': [0.01, 0.1, 1.0, 10.0, 100.0],
    'Lasso': [0.001, 0.01, 0.05, 0.1, 0.5]
}

results = []
best_models = {}
test_predictions = {}

for n in horizons:
    sub = model_df[feature_cols + [f'target_{n}m']].dropna(subset=[f'target_{n}m']).copy()
    X = sub[feature_cols]
    y = sub[f'target_{n}m']

    n_total = len(sub)
    n_train = int(0.70 * n_total)
    n_val = int(0.85 * n_total)

    X_train, y_train = X.iloc[:n_train].copy(), y.iloc[:n_train]
    X_val, y_val = X.iloc[n_train:n_val].copy(), y.iloc[n_train:n_val]
    X_test, y_test = X.iloc[n_val:].copy(), y.iloc[n_val:]

    # Median imputation using training set medians only (no data leakage)
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    if n == 1:
        print(
            f"\nChronological Split (1m): "
            f"Train {X_train.index[0].date()} to {X_train.index[-1].date()} ({len(X_train)}), "
            f"Val {X_val.index[0].date()} to {X_val.index[-1].date()} ({len(X_val)}), "
            f"Test {X_test.index[0].date()} to {X_test.index[-1].date()} ({len(X_test)})"
        )

    best_overall_val = np.inf
    best_overall_name = None

    for name, alphas in model_configs.items():
        best_val_rmse = np.inf
        best_pipe = None
        best_alpha = None

        for alpha in alphas:
            if name == 'LinearRegression':
                model = LinearRegression()
            elif name == 'Ridge':
                model = Ridge(alpha=alpha)
            elif name == 'Lasso':
                model = Lasso(alpha=alpha, max_iter=10000)

            pipe = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            pipe.fit(X_train, y_train)
            val_rmse = np.sqrt(mean_squared_error(y_val, pipe.predict(X_val)))

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_pipe = pipe
                best_alpha = alpha

        y_pred = best_pipe.predict(X_test)
        results.append({
            'Horizon': f'{n}m',
            'Model': name,
            'Best_Alpha': best_alpha if best_alpha is not None else '-',
            'Val_RMSE': round(best_val_rmse, 4),
            'Test_MAE': round(mean_absolute_error(y_test, y_pred), 4),
            'Test_RMSE': round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
            'Test_R2': round(r2_score(y_test, y_pred), 4)
        })
        best_models[(n, name)] = best_pipe

        if best_val_rmse < best_overall_val:
            best_overall_val = best_val_rmse
            best_overall_name = name
            test_predictions[n] = (best_overall_name, y_test, y_pred)

res_df = pd.DataFrame(results)
print("\nTest Evaluation Results:")
print(res_df.to_string(index=False))

# 5. Result Visualizations
pivot_rmse = res_df.pivot(index='Horizon', columns='Model', values='Test_RMSE').loc[['1m', '3m', '6m', '12m']]
pivot_rmse.plot(marker='o', figsize=(8, 4.5))
plt.title('Test RMSE by Forecast Horizon')
plt.ylabel('RMSE (percentage points)')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, n in zip(axes.flat, horizons):
    model_name, y_test, y_pred = test_predictions[n]
    ax.plot(y_test.index, y_test.values, label='Actual', color='black', lw=1.5)
    ax.plot(y_test.index, y_pred, label=f'Predicted ({model_name})', color='crimson', ls='--')
    ax.set_title(f'{n}-Month Horizon (Selected: {model_name})')
    ax.set_ylabel('Inflation (%)')
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\nStandardized Lasso Coefficients by Horizon:")
coef_table = pd.DataFrame({f'{n}m': best_models[(n, 'Lasso')].named_steps['model'].coef_ for n in horizons}, index=feature_cols)
print(coef_table.round(3))