import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("file:///C:/MLOps/mlruns")

EXPERIMENT_NAME = "BGL_Log_Anomaly_Model_Comparison"
REGISTERED_MODEL_NAME = "Best_BGL_Anomaly_Model"

client = MlflowClient()

experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1_score DESC"]
)

best_run = runs.iloc[0]
best_run_id = best_run["run_id"]
best_model_name = best_run["tags.mlflow.runName"]
best_f1 = best_run["metrics.f1_score"]

print("Best Model:", best_model_name)
print("Best F1 Score:", best_f1)
print("Best Run ID:", best_run_id)

# Tag the best run
client.set_tag(best_run_id, "BEST_MODEL", "TRUE")
client.set_tag(best_run_id, "selection_metric", "f1_score")

# Register best model
model_uri = f"runs:/{best_run_id}/{best_model_name}"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=REGISTERED_MODEL_NAME
)

print("Registered Model Version:", registered_model.version)

# Promote to Production
client.transition_model_version_stage(
    name=REGISTERED_MODEL_NAME,
    version=registered_model.version,
    stage="Production",
    archive_existing_versions=True
)

print("Best model registered and moved to Production")

client.set_model_version_tag(
    name=REGISTERED_MODEL_NAME,
    version=registered_model.version,
    key="best_model_name",
    value=str(best_model_name)
)

client.set_model_version_tag(
    name=REGISTERED_MODEL_NAME,
    version=registered_model.version,
    key="f1_score",
    value=str(best_f1)
)

client.set_model_version_tag(
    name=REGISTERED_MODEL_NAME,
    version=registered_model.version,
    key="selection_reason",
    value="Selected automatically based on highest F1-score"
)