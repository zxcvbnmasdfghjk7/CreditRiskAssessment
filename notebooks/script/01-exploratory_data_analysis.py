#!/usr/bin/env python
# coding: utf-8

get_ipython().run_line_magic('load_ext', 'autoreload')
get_ipython().run_line_magic('autoreload', '2')


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import chi2_contingency
import statsmodels.api as sm

from credit_assessment.dataset import clean_dataset

# Set Seaborn theme
sns.set_theme(style = 'whitegrid')


df = clean_dataset()


df.describe()


df


df.describe()


df.info()


# Display unique values of catagorical variables
print("----------------------------------------")
for col in df.columns:
    if df[col].dtype == "category":
        print(f"Unique Values of {col}")
        print(df[col].unique())
print("----------------------------------------")


# Display percentage of missing values
print("----------------------------------------")
for col in df.columns:
    print(f"{col} contains {np.round((df[col].isna().sum() / len(df)) * 100, 2)}% of missing values")
print("----------------------------------------")


# None of the variables don't have any missing / NaN values.

fig, axes = plt.subplots(ncols = 3, nrows = 8, figsize = (12, 21), layout = "constrained")

# Convert 2D to 1D axis
axes = axes.flatten()

for i, col in enumerate(df.columns):
    if df[col].dtype == "category":
            sns.countplot(y = df[col], ax = axes[i])
            axes[i].set_xlabel("Frequency")
            axes[i].set_title(f"Plot of {col}")
    elif df[col].dtype == "int64":
            sns.histplot(x = df[col], ax = axes[i], kde = True)
            axes[i].set_ylabel("Frequency")
            axes[i].set_title(f"Plot of {col}")

for i in range(len(df.columns), len(axes)):
        fig.delaxes(axes[i])

fig.suptitle("Univariate Plots for all Variables")


# Generate Scatterplot between duration and credit amount.
fig, axes = plt.subplots(nrows = 1, ncols = 3, figsize = (21, 7))

# Plot for duration and credit_amount
sns.scatterplot(y = df['duration'], x = df['credit_amount'], ax = axes[0])

axes[0].set_xlabel('Credit Amount')
axes[0].set_ylabel('Duration')

axes[0].set_title("Plot of Duration & Credit Amount")

# Plot for age and duration
sns.scatterplot(y = df['duration'], x = df['age'], ax = axes[1])
axes[1].set_xlabel('Age')
axes[1].set_ylabel('Duration')

axes[1].set_title("Plot of Duration & Age")

# Plot for age and credit_amount
sns.scatterplot(y = df['credit_amount'], x = df['age'], ax = axes[2])
axes[2].set_xlabel('Age')
axes[2].set_ylabel('Credit Amount')

axes[2].set_title("Plot of Credit Amount & Age")

# Set fig title
fig.suptitle('Scatterplot(s) of Age, Duration and Credit Amount')


# * There is some form of correlation between credit_amount & duration, we need to confirm using correlation matrix.
# * Investigating Age with Duration, it does appear that there is no correlation, same as credit_amount and age. Verify using Correlation Matrix/Heatmap

# Function to compute Cramer's V.
def cramers_v(x, y):
    # Create table
    tab = pd.crosstab(x, y)
    chi2_stat, p_val, dof, expected = chi2_contingency(tab)

    # Calculate Cramer's V
    n = tab.sum().sum()
    phi2 = chi2_stat / n
    r, k = tab.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    k_corr = k - (k - 1) * (k - 2) / (n - 1)
    r_corr = r - (r - 1) * (r - 2) / (n - 1)
    v = np.sqrt(phi2corr / min(k_corr - 1, r_corr - 1))
    return v

# List of categorical variables
category_val = df.columns

# Initialize a DataFrame to store the results
cramers_v_matrix = pd.DataFrame(index=category_val, columns=category_val).astype("float")

# Calculate Cramér's V for each pair of variables
for var1 in category_val:
    for var2 in category_val:
        cramers_v_matrix.loc[var1, var2] = cramers_v(df[var1], df[var2])


# Generate Correlarion Heatmap
fig, ax = plt.subplots(ncols = 1, nrows = 2, figsize = (14, 21))

sns.heatmap(df.corr(numeric_only = True), annot = True, fmt = '.3f', cmap = 'coolwarm', vmin = -1, vmax = 1, ax = ax[0])
ax[0].set_title("Correlation Matrix for Numeric Variables")

sns.heatmap(cramers_v_matrix, annot = True, fmt = '.2f', cmap = 'coolwarm', vmin = -1, vmax = 1, ax = ax[1])
ax[1].set_title("Cramer's V heatmap for all Categorical Variables")


# Taking the correlation value using 3 deciminal points, 
# * We can sense that credit_amount and duration has a correlation of 0.625, which is strongly/highly but not heavily correlated.
# * duration and credit_amount are weakly correlated with age.
# 
# For comparing categorical variables, 
# * We observe that all categories have weak correlation, with the max Cramer's V value is 0.35. 

# Compute Logarithmic and Squared Transformation?
fig, ax = plt.subplots(nrows = 2, ncols = 2, figsize = (21, 9), layout = 'constrained')

# Plot log, raw and QQ-plot
sns.histplot(x = df['credit_amount'], hue = df['class'], ax = ax[0, 0])
ax[0, 0].set_ylabel('Frequency')
ax[0, 0].set_xlabel('Credit Amount')
ax[0, 0].set_title('Plot of credit_amount')

sns.histplot(x = np.log(df['credit_amount']), hue = df['class'], ax = ax[0, 1])
ax[0, 1].set_ylabel('Frequency')
ax[0, 1].set_xlabel('Credit Amount')
ax[0, 1].set_title('Plot of Log-applied Transformation on Credit Amount')

_ = sm.qqplot(df['credit_amount'], line = '45', fit = True, ax = ax[1, 0])
ax[1,0].set_title("QQ-Plot of credit_amount")

_ = sm.qqplot(np.log(df['credit_amount']), line = '45', fit = True, ax = ax[1, 1])
ax[1,1].set_title("QQ-Plot of log-transformed credit_amount")


# Applying log transformation puts it into a normal distribution, but the QQ-plot suggests that the 'S' shaped curve indicates that it is leptokurtic (i.e heavily-tailed outlier) before it somewhat aligns with the 45' degree trend after it was log-transformed.

# Seperate numerical and categorical variables.
category_val = []
numeric_val = []

# Loop through all columns.
for col in df.columns:
    if df[col].dtype == 'category':
        category_val.append(col)
    elif df[col].dtype == 'int64':
        numeric_val.append(col)


# 
