import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Data load 
df = pd.read_csv("blinkit_data.csv")
print(df.head())
#====================================================================================================================
# Data Cleaning 
#====================================================================================================================

print(df.info())
#check missing value or isnull value
print(df.isnull().sum())
# Check duplicate rows
print("Duplicate Rows:", df.duplicated().sum())
#Remove duplicates
df = df.drop_duplicates()
# Select numerical columns
numeric_columns = df.select_dtypes(include=np.number).columns
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())
    print(df.isnull().sum())
    # Cleaned dataset preview
print(df.head())
#====================================================================================================================
#EDA
#====================================================================================================================
print(df.shape[0])
print(df.dtypes)
#Descriptive Statistics — Numerical
print(df.describe())
#Categorical Statistics
print(df.describe(include='object'))

numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    print("Mean:",df[col].mean())
    print("Median:", df[col].median())
    print("Std:", df[col].std())
    print("max:",df[col].max())
    print("min:",df[col].min())
    print("Range:",df[col].max()-df[col].min())
 
# Save cleaned dataset
df.to_csv("cleaned_blinkit_data.csv", index=False)
