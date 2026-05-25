# ============================================
# Exploratory Data Analysis (EDA) Project
# ============================================

# STEP 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------
# STEP 2: Load Dataset
# --------------------------------------------
# Replace 'data.csv' with your dataset file name

df = pd.read_csv("data.csv")

# --------------------------------------------
# STEP 3: Basic Information
# --------------------------------------------

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------------------
# STEP 4: Statistical Summary
# --------------------------------------------

print("\nStatistical Summary:")
print(df.describe())

# --------------------------------------------
# STEP 5: Handle Missing Values
# --------------------------------------------

# Fill numerical missing values with mean
numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())

# --------------------------------------------
# STEP 6: Correlation Analysis
# --------------------------------------------

correlation_matrix = df[numeric_columns].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

# --------------------------------------------
# STEP 7: Data Visualization
# --------------------------------------------

# Histogram for all numeric columns
df[numeric_columns].hist(figsize=(12, 10))
plt.suptitle("Histograms of Numerical Features")
plt.show()

# --------------------------------------------
# Correlation Heatmap
# --------------------------------------------

plt.figure(figsize=(10, 8))

plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='nearest')
plt.colorbar()

plt.xticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns,
           rotation=90)

plt.yticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns)

plt.title("Correlation Heatmap")
plt.show()

# --------------------------------------------
# Boxplot for Outlier Detection
# --------------------------------------------

for col in numeric_columns:
    plt.figure(figsize=(6, 4))
    plt.boxplot(df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

# --------------------------------------------
# Scatter Plot Between Two Important Columns
# --------------------------------------------

if len(numeric_columns) >= 2:
    x_col = numeric_columns[0]
    y_col = numeric_columns[1]

    plt.figure(figsize=(6, 5))
    plt.scatter(df[x_col], df[y_col])

    plt.xlabel(x_col)
    plt.ylabel(y_col)

    plt.title(f"{x_col} vs {y_col}")
    plt.show()

# --------------------------------------------
# STEP 8: Insights
# --------------------------------------------

print("\nEDA INSIGHTS")

# Find strongest correlation
corr_pairs = correlation_matrix.unstack()

# Remove self-correlation
corr_pairs = corr_pairs[corr_pairs != 1]

strongest_corr = corr_pairs.abs().idxmax()

print(f"\nStrongest Correlation: {strongest_corr}")
print(f"Correlation Value: {corr_pairs[strongest_corr]}")

print("\nPossible Observations:")
print("- Check which features highly affect the target variable")
print("- Identify outliers from boxplots")
print("- Observe feature distributions using histograms")
print("- Use heatmap to understand relationships")

# --------------------------------------------
# STEP 9: Save Cleaned Dataset
# --------------------------------------------

df.to_csv("cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")