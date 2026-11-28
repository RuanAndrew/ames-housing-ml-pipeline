# Testes e validação

## Tipos de teste

### Unitários

- `tests/test_data_processing.py`: limpeza, engenharia de atributos, separação target/features, inferência de tipos, encoder, pré-processador, pipeline, defaults e validação de colunas.
- `tests/test_predict.py`: criação de artefatos temporários, carregamento do pipeline, previsão por dict/DataFrame, faixa empírica, defaults e tratamento de artefatos ausentes.

Os testes de inferência criam artefatos pequenos e isolados em diretório temporário. Eles não dependem do modelo real, de acesso ao Kaggle ou de treinamento com Optuna.

### Integração PostgreSQL (opcional)

`tests/test_database_integration.py` executa somente consultas de leitura. Por segurança, ele só é ativado quando `AMES_TEST_DATABASE_URL` está definida. Sem essa variável, os testes são ignorados automaticamente.

As verificações cobrem tabelas, Views e a cardinalidade da `vw_imoveis_dashboard`. A suíte não cria, altera ou remove objetos do banco. `AMES_TEST_DATABASE_URL` pode apontar para o mesmo banco informado em `DATABASE_URL`, caso você queira utilizar uma única base para a aplicação e os testes. Como os testes atuais são somente de leitura, essa configuração é adequada. Se forem adicionados testes que modifiquem dados, utilize uma base isolada.

## Instalação

Na raiz do projeto, com a venv ativada:

```powershell
python -m pip install -r requirements.txt
```

O repositório mantém um único arquivo de dependências, que reúne as bibliotecas do pipeline, do PostgreSQL, do dashboard Streamlit e dos testes.

## Executar

Todos os testes unitários e de integração habilitados:

```powershell
python -m pytest
```

Somente unitários:

```powershell
python -m pytest -m "not integration"
```

Somente integração PostgreSQL:

```powershell
python -m pytest -m integration
```

Relatório de cobertura:

```powershell
python -m pytest --cov=src --cov-report=term-missing
```

## Ativar testes de integração no PowerShell

Informe uma URL de conexão que tenha permissão de leitura no banco de teste. Exemplo de formato (substitua usuário e senha localmente):

```powershell
$env:AMES_TEST_DATABASE_URL = "postgresql+psycopg://USUARIO:SENHA@localhost:5432/ames_housing"
python -m pytest -m integration
```

A URL não deve ser gravada no código nem enviada em logs públicos. Remova a variável da sessão após o teste:

```powershell
Remove-Item Env:AMES_TEST_DATABASE_URL
```
