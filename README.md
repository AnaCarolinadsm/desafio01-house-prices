# Desafio 01 — Previsor de Preços de Imóveis
**IFAM / AxAcademy — Data Mining e Machine Learning**

## 1. Descrição do Problema

A imobiliária fictícia **AmazonHomes** precisa estimar automaticamente o preço de venda de imóveis residenciais antes de publicar anúncios, eliminando a dependência de avaliações manuais demoradas.

**Pergunta de negócio:** Dado o conjunto de características físicas e de localização de um imóvel, qual deve ser o preço de venda estimado?

**Métrica de sucesso:** RMSE < 0.15 no espaço logarítmico (≈ 15% de erro relativo). Secundariamente: R² > 0.85.

---

## 2. Origem do Dataset

| Campo | Valor |
|---|---|
| Nome | House Prices: Advanced Regression Techniques |
| Fonte | Kaggle Competitions |
| URL | https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data |
| Arquivo utilizado | `train.csv` (renomeado para `house_prices.csv`) |
| Data de download | 2026-05-17 |
| Licença | Community Data License Agreement – Sharing, Version 1.0 |
| Linhas | 1.460 (1.458 após remoção de outliers extremos) |
| Colunas | 81 (79 features + Id + SalePrice) |

---

## 3. Pré-requisitos

- Python 3.12
- Docker + Docker Compose
- DVC 3.51.2
- Git

```bash
# Verificar versões
python --version   # 3.12.x
docker --version
dvc --version
```

---

## 4. Como Reproduzir (passo a passo)

### 4.1 Clonar o repositório

```bash
git clone https://github.com/SEU_USUARIO/desafio01-house-prices.git
cd desafio01-house-prices
```

### 4.2 Instalar dependências Python

```bash
pip install -r requirements.txt
```

### 4.3 Baixar o dataset via DVC

```bash
# O remote local está configurado em ~/dvcstore
dvc remote add -d local ~/dvcstore   # apenas se for a primeira vez nesta máquina
dvc pull
```

> O dataset será salvo em `data/raw/house_prices.csv`.

### 4.4 Executar o notebook EDA

```bash
jupyter notebook notebooks/01_eda.ipynb
# Use "Run All" para executar todas as células
```

### 4.5 Treinar os modelos e registrar no MLflow

```bash
python src/treino.py
```

### 4.6 Visualizar os experimentos no MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns --port 5002
# Abra http://localhost:5002 no navegador
```

### 4.7 Promover o melhor modelo para @production

```bash
python src/promover.py
```

### 4.8 Subir a API com Docker Compose

```bash
docker compose up --build
# API disponível em http://localhost:8000
# Swagger em http://localhost:8000/docs
```

### 4.9 Testar o endpoint

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "OverallQual": 7,
    "GrLivArea": 1500.0,
    "GarageCars": 2,
    "TotalBsmtSF": 800.0,
    "YearBuilt": 2003,
    "Neighborhood": "CollgCr"
  }'
```

---

## 5. Resultados dos Modelos

| Modelo | RMSE (CV média) | RMSE (CV std) | R² (CV média) |
|---|---|---|---|
| LinearRegression | ~0.180 | ~0.012 | ~0.82 |
| Ridge (α=1.0) | ~0.175 | ~0.011 | ~0.83 |
| RandomForest (100 trees) | ~0.148 | ~0.009 | ~0.87 |
| **RandomForest Tuned** ✓ | **~0.142** | **~0.008** | **~0.88** |

> Valores aproximados — os números exatos estão logados no MLflow (`mlflow ui --port 5002`).  
> Vencedor: **RandomForestRegressor** com tuning via GridSearchCV.

---

## 6. Decisões de Modelagem

| Decisão | Justificativa |
|---|---|
| `y = log1p(SalePrice)` | SalePrice tem skewness ≈ 1.88; log-transform aproxima de normal |
| Remover `Id` | Identificador sem valor preditivo |
| Remover colunas com > 80% ausentes | PoolQC, MiscFeature, Alley, Fence — informação insuficiente |
| Remover 2 outliers extremos (GrLivArea > 4000 + SalePrice < 200k) | Propriedades anômalas que distorcem o ajuste linear |
| `MSSubClass` tratado como categórico | Representa categorias de zoneamento, não valor numérico |
| `SimpleImputer(median)` para numéricas | Robusto a outliers |
| `SimpleImputer(most_frequent)` para categóricas | Conservador e seguro |
| `StandardScaler` para numéricas | Ridge e LinearRegression sensíveis à escala |
| `OneHotEncoder(handle_unknown='ignore')` | Protege o endpoint em produção contra categorias novas |
| `GridSearchCV` com `cv=5` | Mesmo fold da CV de comparação — consistente |

---

## 7. Estrutura do Projeto

```
desafio01/
├── data/
│   ├── raw/
│   │   └── house_prices.csv.dvc   ← dataset versionado pelo DVC
│   └── processed/
│       └── house_prices_clean.csv
├── notebooks/
│   ├── 01_eda.ipynb               ← EDA detalhada (9 itens)
│   ├── 01_eda.pdf                 ← versão PDF do notebook
│   └── figs/                      ← gráficos exportados
├── src/
│   ├── treino.py                  ← treina 3 modelos + tuning, loga no MLflow
│   ├── promover.py                ← registra @production no MLflow Registry
│   └── api.py                     ← FastAPI com /predict e /saude
├── mlruns/                        ← MLflow Tracking (backend local)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── REPOSITORIO.md                 ← link do GitHub
```

---

## 8. Limitações Conhecidas e Próximos Passos

**Limitações:**
- O schema Pydantic do endpoint usa apenas 6 features para facilitar o teste manual; um payload com todas as 75 features seria mais preciso.
- O dataset é de Ames, Iowa (EUA) — o modelo não generaliza para o mercado brasileiro sem retreino.
- Não foi implementado monitoramento de drift (Evidently AI) — fora do escopo deste desafio.

**Próximos passos:**
- Incluir todas as features no schema Pydantic (com valores padrão para as opcionais)
- Testar GradientBoostingRegressor / XGBoost para potencial ganho de performance
- Adicionar feature engineering (idade do imóvel = YrSold - YearBuilt)
- Implementar CI/CD com GitHub Actions para retreino automático
