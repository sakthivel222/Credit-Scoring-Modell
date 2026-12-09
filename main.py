import pandas as pd
from sklearn.datasets import fetch_openml

credit=fetch_openml(name="credit-g",version=1,as_frame=True)
df=credit.frame
df.to_csv("dataset/credit_data.csv",index=False)
print(df.head())
print(df.shape)
print(df.columns)
print(df["class"].value_counts())

# phase3

print(df.dtypes)
print(df.info())
print(df.describe())
print(df.isnull().sum())



