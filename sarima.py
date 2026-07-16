import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")

#Data Preprocessing and loading
df = pd.read_csv("G10F13.csv")
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)
df.sort_index(inplace=True)

# Log transform to stabilize variance
df['log_value'] = np.log(df['value'])

#ADF
def adf_test(series, label=''):
    result = adfuller(series.dropna(), autolag='AIC')
    print(f"ADF Test: {label}")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    print("-" * 30)

# Original series
adf_test(df['value'], 'Original Series')

# First difference of log
df['diff1'] = df['log_value'].diff()
adf_test(df['diff1'], '1st Difference (log)')

# Seasonal difference (lag=12)
df['seasonal_diff'] = df['log_value'].diff(12)
adf_test(df['seasonal_diff'], 'Seasonal Difference (lag=12)')

# Combined seasonal + first difference
df['seasonal_diff1'] = df['diff1'].diff(12)
adf_test(df['seasonal_diff1'], '1st + Seasonal Difference')

#ACF and PACF
fig, ax = plt.subplots(2, 1, figsize=(12, 8))
plot_acf(df['seasonal_diff1'].dropna(), lags=20, ax=ax[0])
plot_pacf(df['seasonal_diff1'].dropna(), lags=20, ax=ax[1])
ax[0].set_title("ACF Plot")
ax[1].set_title("PACF Plot")
plt.tight_layout()
plt.show()

#Seasonal Decomposition
decomposition = seasonal_decompose(df['value'], model='multiplicative', period=12)
decomposition.plot()
plt.suptitle("Seasonal Decomposition", fontsize=14)
plt.tight_layout()
plt.show()

#Training and Testing
train = df.iloc[:-12]
test = df.iloc[-12:]

#SARIMA Model
model = SARIMAX(train['log_value'],
                order=(0, 1, 1),
                seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False)

results = model.fit(disp=False)
results.plot_diagnostics(figsize=(12, 6))
plt.tight_layout()
plt.show()

print("\n=== SARIMAX Model Summary ===")
print(results.summary())

#Forecasting
forecast = results.get_forecast(steps=12)
forecast_mean = np.exp(forecast.predicted_mean)
forecast_ci = np.exp(forecast.conf_int())

#Evaluation
actual = test['value']
mae = mean_absolute_error(actual, forecast_mean)
rmse = np.sqrt(mean_squared_error(actual, forecast_mean))
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

#Plotting the forecast
plt.figure(figsize=(12, 5))
plt.plot(train.index, np.exp(train['log_value']), label='Train')
plt.plot(test.index, actual, label='Actual')
plt.plot(test.index, forecast_mean, label='Forecast', color='green')
plt.fill_between(test.index,
                 forecast_ci.iloc[:, 0].values,
                 forecast_ci.iloc[:, 1].values,
                 color='pink', alpha=0.3)
plt.title('SARIMA Forecast vs Actual (Next 12 Months)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
