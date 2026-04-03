import mlflow
import mlflow.xgboost
import pickle
import pandas as pd
from sklearn.metrics import accuracy_score


mlflow.set_tracking_uri("file:///C:/mlruns")
mlflow.set_experiment("loan_prediction")

with open("models/ml1.pkl","rb") as f:
    model = pickle.load(f)

x_test = pd.read_csv("test_data/x_test.csv")
y_test = pd.read_csv("test_data/y_test.csv").values.ravel()

mlflow.set_experiment("loan_prediction")

with mlflow.start_run():

    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)

    mlflow.log_params(model.get_params())

    mlflow.log_metric("accuracy", acc)

    mlflow.xgboost.log_model(model, "model")

    print("Tracked Accuracy:", acc)