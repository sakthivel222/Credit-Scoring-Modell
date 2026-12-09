import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("dataset/credit_data.csv")
print(df.head())

plt.hist(df["age"],bins=20)
plt.title("histogram")
plt.xlabel("age")
plt.ylabel("frequency")
plt.show()