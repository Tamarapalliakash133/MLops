import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import pickle
data = pd.read_csv("loan_ml_dataset_v2.csv")

enc1 = LabelEncoder()
enc2 = LabelEncoder()

data["employment_status"] = enc1.fit_transform(data["employment_status"])
data["loan_approved"] = enc2.fit_transform(data["loan_approved"])


x = data.iloc[:,:-1]
y = data["loan_approved"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.3,random_state=42)

model = XGBClassifier(
    subsample =  0.6,
    reg_lambda =  1,
    reg_alpha =  0.01,
    n_estimators =  200,
    min_child_weight =  2,
    max_depth = 4,
    learning_rate =  0.01, 
    gamma =  0,
    colsample_bytree =  1.0
    )


model.fit(x_train,y_train)

with open("ml1.pkl","wb") as f:
    pickle.dump(model,f)

with open("enc1.pkl","wb") as f1:
    pickle.dump(enc1,f1)

with open("enc2.pkl","wb") as f3:
    pickle.dump(enc2,f3)



x_test.to_csv("x_test.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

