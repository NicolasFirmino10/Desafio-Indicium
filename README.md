# Análise de Filmes IMDB - Desafio Indicium

## O que é isso?

Este é um projeto de análise de dados sobre filmes.

Vou analisar dados de filmes do IMDB para descobrir o que faz um filme dar certo.

## Como usar:

### 1. Instalar as coisas necessárias
```bash
pip install -r requirements.txt
```

### 2. Rodar a análise
```bash
python analise_filmes.py
```

### 3. Ver o notebook detalhado
```bash
jupyter notebook analise_exploratoria.ipynb
```

## Arquivos importantes

- `analise_filmes.py` - Script principal (rode este!)
- `analise_exploratoria.ipynb` - Notebook com análise detalhada
- `data/desafio_indicium_imdb.csv` - Dados dos filmes
- `models/modelo_imdb.pkl` - Modelo treinado
- `requirements.txt` - Bibliotecas necessárias

## Principais Análises Realizadas

1. **Análise Exploratória de Dados (EDA)**
   - Distribuição de notas IMDB (999 filmes, 1920-2020)
   - Análise temporal por décadas
   - Gêneros mais populares e suas características
   - Correlações entre variáveis numéricas
   - Análise de faturamento por gênero

2. **Análise de Texto (Overview)**
   - Processamento de linguagem natural
   - Identificação de palavras-chave por gênero
   - Análise de frequência de termos
   - Viabilidade de classificação automática

3. **Modelo Preditivo**
   - Random Forest Regressor para notas IMDB
   - Feature engineering e encoding
   - Avaliação com RMSE, R², MAE
   - Análise de importância das features

## Principais Insights

- **Número de votos** é o melhor preditor de sucesso (48.7% importância)
- **Duração ideal:** 120-150 minutos para melhor recepção
- **Gêneros de qualidade:** Drama, Biography, History
- **Gêneros comerciais:** Action, Adventure, Animation
- **Meta Score** correlaciona fortemente com nota IMDB (0.271)
- **Análise de texto** permite classificar gêneros com ~70% precisão

## Modelo de Machine Learning

O modelo desenvolvido utiliza **Random Forest Regressor** para prever notas do IMDB com base em:
- Gênero do filme
- Duração
- Ano de lançamento
- Diretor
- Elenco principal
- Número de votos
- Meta Score

**Performance do Modelo:**
- Feature mais importante: Número de votos (48.7%)

## Recomendações para Produção

### Para Maximizar Qualidade:
- **Gênero:** Drama/Biography com narrativa forte
- **Duração:** 120-150 minutos
- **Foco:** Roteiro excepcional e direção experiente

### Para Maximizar Faturamento:
- **Gênero:** Action/Adventure/Animation
- **Duração:** 130-140 minutos  
- **Estratégia:** Elenco conhecido + marketing robusto

### Estratégia Híbrida:
- **Drama com elementos de ação/aventura**
- **Temas universais** (família, amor, superação)
- **Diretor renomado + elenco reconhecido**

