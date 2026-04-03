import logging
import mlflow
import pickle
import pandas as pd
from sklearn.metrics import accuracy_score

logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("Starting tracking script")

try:
    mlflow.set_tracking_uri("file:///./mlruns")
    mlflow.set_experiment("loan_prediction")

    logging.info("MLflow initialized")

    # Load model
    with open("models/ml1.pkl","rb") as f:
        model = pickle.load(f)

    logging.info("Model loaded")

    # Load test data
    x_test = pd.read_csv("test_data/x_test.csv")
    y_test = pd.read_csv("test_data/y_test.csv").values.ravel()

    logging.info("Test data loaded")

    with mlflow.start_run():

        y_pred = model.predict(x_test)
        acc = accuracy_score(y_test, y_pred)

        logging.info(f"Accuracy: {acc}")

        mlflow.log_metric("accuracy", acc)

except Exception as e:
    logging.error(f"Error occurred: {e}")


