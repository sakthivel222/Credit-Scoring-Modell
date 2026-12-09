import joblib
import pandas as pd

model=joblib.load("credit_scoring_model.pkl")

df=pd.read_csv("dataset/credit_data.csv")

sample=df.drop('class',axis=1).iloc[[0]]

predictions=model.predict(sample)


print("credit save prediction:",predictions[0])
