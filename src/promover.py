import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("./mlruns")
client = MlflowClient()

MODEL_NAME = "previsor_imoveis"

exp = client.get_experiment_by_name("previsor_imoveis")
runs = client.search_runs(exp.experiment_id, order_by=["metrics.rmse_cv_best ASC"])
best_run = runs[0]
artifact_uri = best_run.info.artifact_uri + "/model"

try:
    client.create_registered_model(MODEL_NAME)
except Exception:
    pass

version = client.create_model_version(
    MODEL_NAME,
    source=artifact_uri,
    run_id=best_run.info.run_id
)
client.set_registered_model_alias(MODEL_NAME, "production", version.version)
print(f"Modelo '{MODEL_NAME}' versao {version.version} promovido para @production")
