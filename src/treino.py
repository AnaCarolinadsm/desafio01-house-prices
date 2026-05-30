import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, GridSearchCV

mlflow.set_tracking_uri("./mlruns")
mlflow.set_experiment("previsor_imoveis")

df = pd.read_csv("data/raw/house_prices.csv")

colunas_remover = ["PoolQC", "MiscFeature", "Alley", "Fence", "Id"]
df = df.drop(columns=colunas_remover, errors="ignore")
df = df[~((df["GrLivArea"] > 4000) & (df["SalePrice"] < 200000))]
df["MSSubClass"] = df["MSSubClass"].astype(str)

TARGET = "SalePrice"
X = df.drop(columns=[TARGET])
y = np.log1p(df[TARGET])

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()

pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat_cols),
])

modelos = {
    "LinearRegression": Pipeline([("pre", pre), ("clf", LinearRegression())]),
    "Ridge": Pipeline([("pre", pre), ("clf", Ridge(alpha=1.0))]),
    "RandomForest": Pipeline([("pre", pre), ("clf", RandomForestRegressor(n_estimators=100, random_state=42))]),
}

for nome, pipe in modelos.items():
    with mlflow.start_run(run_name=nome):
        cv = cross_validate(pipe, X, y, cv=5,
                            scoring=["neg_root_mean_squared_error", "r2"],
                            return_train_score=False)
        rmse_mean = -cv["test_neg_root_mean_squared_error"].mean()
        rmse_std = cv["test_neg_root_mean_squared_error"].std()
        r2_mean = cv["test_r2"].mean()

        mlflow.log_param("modelo", nome)
        mlflow.log_metric("rmse_cv_mean", rmse_mean)
        mlflow.log_metric("rmse_cv_std", rmse_std)
        mlflow.log_metric("r2_cv_mean", r2_mean)

        pipe.fit(X, y)
        mlflow.sklearn.log_model(pipe, "model")
        print(f"{nome}: RMSE={rmse_mean:.4f} +/- {rmse_std:.4f}  R2={r2_mean:.4f}")

with mlflow.start_run(run_name="RandomForest_tuned"):
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 10, 20]
    }
    pipe_rf = Pipeline([("pre", pre), ("clf", RandomForestRegressor(random_state=42))])
    gs = GridSearchCV(pipe_rf, param_grid, cv=5,
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)

    mlflow.log_params(gs.best_params_)
    mlflow.log_metric("rmse_cv_best", -gs.best_score_)
    mlflow.sklearn.log_model(gs.best_estimator_, "model")
    print(f"RandomForest_tuned: RMSE={-gs.best_score_:.4f}  params={gs.best_params_}")
