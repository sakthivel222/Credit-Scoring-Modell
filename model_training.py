import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


from sklearn.metrics import ( accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score
)
import joblib



df=pd.read_csv("dataset/credit_data.csv")

X=df.drop('class',axis=1)
Y=df["class"]

numeric_columns=X.select_dtypes(include=np.number).columns.tolist()
categorical_columns=X.select_dtypes(exclude=np.number).columns.tolist()

numeric_pipeline=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
categorical_pipeline=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))])
preprocessor=ColumnTransformer([("num",numeric_pipeline,numeric_columns),("cat",categorical_pipeline,categorical_columns)])

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

# logisticRegression

model1=Pipeline([("preprocessor",preprocessor),("classifier",LogisticRegression(max_iter=2000))])
model1.fit(X_train,Y_train)
pred1=model1.predict(X_test)
print(pred1)

# DecisionTree

model2=Pipeline([("preprocessor",preprocessor),("classifier",DecisionTreeClassifier(max_depth=6,random_state=42))])
model2.fit(X_train,Y_train)
pred2=model2.predict(X_test)
print(pred2)

# Randomforest

model3=Pipeline([("preprocessor",preprocessor),("classifier",RandomForestClassifier(n_estimators=200,max_depth=8,random_state=42))])
model3.fit(X_train,Y_train)
pred3=model3.predict(X_test)
print(pred3)

print("logistics")
print(pred1[:10])
print("Decisiontree")
print(pred2[:10])
print("Randomforest")
print(pred3[:10])
# evaluations 
def evaluate_model(name,Y_test,predictions):
    print("\n",name)
    print("accuracy:",accuracy_score(Y_test,predictions))
    print("precisions:",precision_score(Y_test,predictions,pos_label="good"))
    print("Recall:",recall_score(Y_test,predictions,pos_label="good"))
    print("F1 score:",f1_score(Y_test,predictions,pos_label="good"))
    print("confusion matrix:")
    print(confusion_matrix(Y_test,predictions))
    print(classification_report(Y_test,predictions))

evaluate_model("Logistic Regression",Y_test,pred1)
evaluate_model("Decision Tree",Y_test,pred2)
evaluate_model("Random Forest",Y_test,pred3)

# roc and aoc curve
def calculate_auc(model, X_test, y_test):

    # Get probability of good credit
    good_index = list(model.classes_).index("good")

    y_probability = model.predict_proba(X_test)[:, good_index]

    # Convert actual labels into binary values
    y_actual = (y_test == "good").astype(int)

    # Calculate AUC
    auc = roc_auc_score(y_actual, y_probability)

    print("ROC-AUC Score:", auc)

    return y_actual, y_probability

y_actual, lr_probability = calculate_auc(
    model1, X_test, Y_test
)

_, dt_probability = calculate_auc(
    model2, X_test, Y_test
)

_, rf_probability = calculate_auc(
    model3, X_test, Y_test
)

from sklearn.metrics import RocCurveDisplay

RocCurveDisplay.from_predictions(
    y_actual, lr_probability,
    name="Logistic Regression"
)

RocCurveDisplay.from_predictions(
    y_actual, dt_probability,
    name="Decision Tree"
)

RocCurveDisplay.from_predictions(
    y_actual, rf_probability,
    name="Random Forest"
)

plt.plot([0, 1], [0, 1], "k--")

plt.title("ROC Curve Comparison")
plt.show()

models = {
    "Logistic Regression": model1,
    "Decision Tree": model2,
    "Random Forest": model3
}

for name, model in models.items():

    index = list(model.classes_).index("good")

    probability = model.predict_proba(X_test)[:, index]

    auc = roc_auc_score(
        (Y_test == "good").astype(int),
        probability
    )

    print(name, "AUC:", auc)

# save the model

best_model=model3

joblib.dump(best_model,"credit_scoring_model.pkl")
print("model saved sucessfully")

