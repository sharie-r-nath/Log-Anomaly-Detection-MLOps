import mlflow
import mlflow.sklearn
import time

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def train_and_log_model(model, model_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):

        start_time = time.time()

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        training_time = time.time() - start_time

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        mlflow.log_param("model_name", model_name)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("training_time", training_time)

        mlflow.sklearn.log_model(model, model_name)

        print(f"{model_name} logged successfully")
        print(f"F1-score: {f1}")

        return {
            "model_name": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "training_time": training_time
        }