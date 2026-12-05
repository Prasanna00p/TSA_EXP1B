# Ex.No: 1B                     CONVERSION OF NON STATIONARY TO STATIONARY DATA
# Date: 05-12-2026
NAME: PRASANNA M

REG NO: 212223040151

DATASET:CAR SALES(2010-2024)

### AIM:
To perform regular differncing,seasonal adjustment and log transformatio on international airline passenger data
### ALGORITHM:
1. Import the required packages like pandas and numpy
2. Read the data using the pandas
3. Perform the data preprocessing if needed and apply regular differncing,seasonal adjustment,log transformation.
4. Plot the data according to need, before and after regular differncing,seasonal adjustment,log transformation.
5. Display the overall results.
### PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

data = pd.read_csv("/content/BMW sales data (2010-2024).csv")

data.columns = data.columns.str.strip()

year_col = 'Year'

sales_col = 'Sales_Volume'

data[year_col] = pd.to_numeric(data[year_col], errors='coerce')
data[sales_col] = pd.to_numeric(data[sales_col], errors='coerce')

data = data.dropna(subset=[year_col, sales_col])

yearly_data = data.groupby(year_col)[sales_col].sum()

yearly_data.index = pd.to_datetime(
    yearly_data.index.astype(int).astype(str),
    format='%Y'
)

yearly_data = yearly_data.sort_index()

data = pd.DataFrame({'Sales': yearly_data})

data['sales_diff'] = data['Sales'] - data['Sales'].shift(1)

result = seasonal_decompose(
    data['Sales'],
    model='additive',
    period=3
)

data['sales_seasonal_diff'] = result.resid

data['sales_log'] = np.log(data['Sales'])

data['sales_log_diff'] = (
    data['sales_log'] - data['sales_log'].shift(1)
)

result = seasonal_decompose(
    data['sales_log_diff'].dropna(),
    model='additive',
    period=3
)

data['sales_log_seasonal_diff'] = np.nan

data.loc[
    result.resid.index,
    'sales_log_seasonal_diff'
] = result.resid

plt.figure(figsize=(12, 4))
plt.plot(data.index, data['Sales'], marker='o', linewidth=2)
plt.title('Original BMW Sales')
plt.xlabel('Year')
plt.ylabel('Sales Volume')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(data.index, data['sales_diff'], marker='o', linewidth=2)
plt.title('Regular Differencing')
plt.xlabel('Year')
plt.ylabel('Differenced Sales')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(data.index, data['sales_seasonal_diff'], marker='o', linewidth=2)
plt.title('Seasonal Adjustment')
plt.xlabel('Year')
plt.ylabel('Seasonally Adjusted Sales')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(data.index, data['sales_log'], marker='o', linewidth=2)
plt.title('Log Transformation')
plt.xlabel('Year')
plt.ylabel('Log(Sales)')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(data.index, data['sales_log_diff'], marker='o', linewidth=2)
plt.title('Log Transformation + Regular Differencing')
plt.xlabel('Year')
plt.ylabel('Diff(Log(Sales))')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(data.index, data['sales_log_seasonal_diff'], marker='o', linewidth=2)
plt.title('Log Transformation + Seasonal Differencing')
plt.xlabel('Year')
plt.ylabel('Seasonal Diff(Log(Sales))')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

data.plot(figsize=(15, 8))
plt.tight_layout()
plt.show()
```

### OUTPUT:


REGULAR DIFFERENCING:


<img width="1175" height="378" alt="image" src="https://github.com/user-attachments/assets/9f6c4142-cc14-45a6-ab23-f29037af0462" />


SEASONAL ADJUSTMENT:

<img width="1175" height="362" alt="image" src="https://github.com/user-attachments/assets/b2c1bfa3-8df5-45e6-8a40-112176834e79" />

LOG TRANSFORMATION:

<img width="1181" height="411" alt="image" src="https://github.com/user-attachments/assets/664e7602-54b3-4041-81b8-ef3fba581d55" />


### RESULT:
Thus we have created the python code for the conversion of non stationary to stationary data on international airline passenger
data.
