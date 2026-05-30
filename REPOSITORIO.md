# REPOSITORIO.md

## Link do Repositório Git

> **Substitua a URL abaixo pelo link do seu repositório público antes de zipar a entrega.**

```
https://github.com/SEU_USUARIO/desafio01-house-prices
```

---

## Instruções para o mentor

Para verificar o histórico de commits e reproduzir o projeto:

```bash
# 1. Clonar o repositório
git clone https://github.com/SEU_USUARIO/desafio01-house-prices.git
cd desafio01-house-prices

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Baixar o dataset via DVC
dvc remote add -d local ~/dvcstore
dvc pull

# 4. Treinar os modelos
python src/treino.py

# 5. Promover o melhor modelo para @production
python src/promover.py

# 6. Subir a API
docker compose up --build
```

O endpoint estará disponível em `http://localhost:8000/docs` (Swagger).
