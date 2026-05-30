from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import mlflow.sklearn
import pandas as pd
import numpy as np
import os
import glob

model = None

COLUNAS_PADRAO = {
    'MSSubClass': 60, 'MSZoning': 'RL', 'LotFrontage': 70.0, 'LotArea': 9600,
    'Street': 'Pave', 'LotShape': 'Reg', 'LandContour': 'Lvl', 'Utilities': 'AllPub',
    'LotConfig': 'Inside', 'LandSlope': 'Gtl', 'Condition1': 'Norm', 'Condition2': 'Norm',
    'BldgType': '1Fam', 'HouseStyle': '2Story', 'OverallCond': 5, 'YearRemodAdd': 2003,
    'RoofStyle': 'Gable', 'RoofMatl': 'CompShg', 'Exterior1st': 'VinylSd',
    'Exterior2nd': 'VinylSd', 'MasVnrType': 'None', 'MasVnrArea': 0.0,
    'ExterQual': 'TA', 'ExterCond': 'TA', 'Foundation': 'PConc', 'BsmtQual': 'TA',
    'BsmtCond': 'TA', 'BsmtExposure': 'No', 'BsmtFinType1': 'GLQ', 'BsmtFinSF1': 0,
    'BsmtFinType2': 'Unf', 'BsmtFinSF2': 0, 'BsmtUnfSF': 0, 'Heating': 'GasA',
    'HeatingQC': 'Ex', 'CentralAir': 'Y', 'Electrical': 'SBrkr', '1stFlrSF': 800,
    '2ndFlrSF': 0, 'LowQualFinSF': 0, 'BsmtFullBath': 0, 'BsmtHalfBath': 0,
    'FullBath': 2, 'HalfBath': 0, 'BedroomAbvGr': 3, 'KitchenAbvGr': 1,
    'KitchenQual': 'TA', 'TotRmsAbvGrd': 7, 'Functional': 'Typ', 'Fireplaces': 0,
    'FireplaceQu': 'NA', 'GarageType': 'Attchd', 'GarageYrBlt': 2003.0,
    'GarageFinish': 'RFn', 'GarageArea': 500, 'GarageQual': 'TA', 'GarageCond': 'TA',
    'PavedDrive': 'Y', 'WoodDeckSF': 0, 'OpenPorchSF': 0, 'EnclosedPorch': 0,
    '3SsnPorch': 0, 'ScreenPorch': 0, 'PoolArea': 0, 'MiscVal': 0,
    'MoSold': 6, 'YrSold': 2008, 'SaleType': 'WD', 'SaleCondition': 'Normal',
}

def encontrar_modelo():
    padroes = [
        "./mlruns/**/model/model.pkl",
        "./mlruns/**/models/*/artifacts/model.pkl",
        "./mlruns/**/*.pkl"
    ]
    for padrao in padroes:
        arquivos = glob.glob(padrao, recursive=True)
        if arquivos:
            return sorted(arquivos)[-1]
    raise FileNotFoundError("Nenhum modelo encontrado em mlruns")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    try:
        mlflow.set_tracking_uri("./mlruns")
        caminho = encontrar_modelo()
        model = mlflow.sklearn.load_model(os.path.dirname(caminho))
        print(f"Modelo carregado de: {caminho}")
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
    yield

app = FastAPI(title="Previsor de Imoveis", lifespan=lifespan)

class ImovelInput(BaseModel):
    OverallQual: int = Field(..., example=7)
    GrLivArea: float = Field(..., example=1500.0)
    GarageCars: int = Field(..., example=2)
    TotalBsmtSF: float = Field(..., example=800.0)
    YearBuilt: int = Field(..., example=2003)
    Neighborhood: str = Field(..., example="CollgCr")

@app.get("/saude")
def saude():
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo nao carregado")
    return {"ok": True, "modelo": "previsor_imoveis@production"}

@app.post("/predict")
def predict(dados: ImovelInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo nao carregado")
    row = dict(COLUNAS_PADRAO)
    row.update({
        'OverallQual': dados.OverallQual,
        'GrLivArea': dados.GrLivArea,
        'GarageCars': dados.GarageCars,
        'TotalBsmtSF': dados.TotalBsmtSF,
        'YearBuilt': dados.YearBuilt,
        'Neighborhood': dados.Neighborhood,
    })
    df = pd.DataFrame([row])
    pred_log = model.predict(df)[0]
    preco = float(np.expm1(pred_log))
    return {"preco_previsto_usd": round(preco, 2)}