import pandas as pd
from sklearn.model_selection import train_test_split
df=pd.read_csv("dataset/credit_data.csv")
print(df.head())
X=df.drop('class',axis=1)
Y=df["class"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
print("original datset",df.shape)
print("X_train",X_train)
print('Y_train',Y_train)
print('X_test',X_test)
print('Y_test',Y_test)

print("target distribution")
print(Y_train.value_counts())
print("target distribution")
print(Y_test.value_counts())