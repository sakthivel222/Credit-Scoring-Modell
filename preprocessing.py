import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
df=pd.read_csv("dataset/credit_data.csv")
print(df.head())
X=df.drop('class',axis=1)
Y=df["class"]
numeric_columns=X.select_dtypes(include=np.number).columns
categorical_columns=X.select_dtypes(exclude=np.number).columns
print(numeric_columns)
print(categorical_columns)
num_imputer=SimpleImputer(strategy='median')
cat_imputer=SimpleImputer(strategy="most_frequent")
encoder=OneHotEncoder(handle_unknown="ignore")
encoded_data=encoder.fit_transform(df[["class"]])
print(encoded_data.toarray())
scaler=StandardScaler()
scaled_data=scaler.fit_transform(df[["age","credit_amount","duration"]])
print(scaled_data)
numeric_pipeline=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
categorical_pipeline=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))])
preprocessor=ColumnTransformer([("num",numeric_pipeline,numeric_columns),("cat",categorical_pipeline,categorical_columns)])

