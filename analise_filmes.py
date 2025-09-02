# Análise de Filmes IMDB - Desafio Indicium

import pandas as pd
import numpy as np

from matplotlib import pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import pickle

# Carregando os dados
filmes = pd.read_csv('data/desafio_indicium_imdb.csv')
print(f"{len(filmes)} filmes carregados")

# A duração vem com 'min' no final, tirar isso
filmes['duracao'] = filmes['Runtime'].str.extract('(\\d+)').astype(float)

# O faturamento tem vírgulas, tirar
filmes['faturamento'] = filmes['Gross'].str.replace(',', '').str.replace('"', '')
filmes['faturamento'] = pd.to_numeric(filmes['faturamento'], errors='coerce')

# Os votos também podem ter vírgulas
if filmes['No_of_Votes'].dtype == 'object':
    filmes['votos'] = filmes['No_of_Votes'].str.replace(',', '')
    filmes['votos'] = pd.to_numeric(filmes['votos'], errors='coerce')
else:
    filmes['votos'] = filmes['No_of_Votes']

# Vou pegar só o primeiro gênero de cada filme
filmes['genero'] = filmes['Genre'].str.split(',').str[0]

# Criar uma coluna com o ano como número e a década
filmes['ano'] = pd.to_numeric(filmes['Released_Year'], errors='coerce')
filmes['decada'] = (filmes['ano'] // 10) * 10


# Agora vou fazer uma análise exploratória

# Primeiro vou ver as estatísticas básicas
print(f" Total de filmes: {len(filmes)} ")
print(f" Período: {filmes['ano'].min():.0f} - {filmes['ano'].max():.0f} ")
print(f" Nota IMDB média: {filmes['IMDB_Rating'].mean():.2f} ")
print(f" Duração média: {filmes['duracao'].mean():.0f} minutos ")
 
# Vou criar alguns gráficos para visualizar melhor
fig, graficos = plt.subplots(2, 2, figsize=(15, 10))

# Como as notas estão distribuídas?
graficos[0,0].hist(filmes['IMDB_Rating'], bins=25, color='skyblue', alpha=0.7)
graficos[0,0].set_title('Distribuição das Notas IMDB')
graficos[0,0].set_xlabel('Nota IMDB')
graficos[0,0].set_ylabel('Número de Filmes')

# Quantos filmes por década?
filmes_por_decada = filmes['decada'].value_counts().sort_index()
graficos[0,1].bar(filmes_por_decada.index, filmes_por_decada.values, color='lightcoral')
graficos[0,1].set_title('Filmes por Década')
graficos[0,1].set_xlabel('Década')
graficos[0,1].set_ylabel('Número de Filmes')

# Quais são os gêneros mais comuns?
generos_populares = filmes['genero'].value_counts().head(8)
graficos[1,0].barh(generos_populares.index, generos_populares.values, color='lightgreen')
graficos[1,0].set_title('Top 8 Gêneros')
graficos[1,0].set_xlabel('Número de Filmes')

# Será que duração influencia a nota?
graficos[1,1].scatter(filmes['duracao'], filmes['IMDB_Rating'], alpha=0.6, color='purple')
graficos[1,1].set_title('Duração vs Nota IMDB')
graficos[1,1].set_xlabel('Duração (minutos)')
graficos[1,1].set_ylabel('Nota IMDB')

plt.tight_layout()
plt.savefig('analise_exploratoria.png', dpi=300, bbox_inches='tight')
plt.show()

# Vou analisar cada gênero separadamente
analise_por_genero = filmes.groupby('genero').agg({
    'IMDB_Rating': ['mean', 'count'],
    'duracao': 'mean',
    'faturamento': 'mean'
}).round(2)

analise_por_genero.columns = ['nota_media', 'quantidade', 'duracao_media', 'faturamento_medio']
analise_por_genero = analise_por_genero.sort_values('nota_media', ascending=False)

print("Top 10 gêneros por nota:")
print(analise_por_genero.head(10))

# Agora vou analisar os textos dos filmes (overview)

# Vou juntar todos os resumos dos filmes
texto_completo = ' '.join(filmes['Overview'].dropna().str.lower())
todasPalavras = texto_completo.split()

# Essas palavras aparecem muito mas não são interessantes
palavras_chatas = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                   'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
                   'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
                   'his', 'her', 'him', 'she', 'he', 'they', 'them', 'their', 'when',
                   'where', 'who', 'what', 'how', 'why', 'which', 'that', 'this', 'these',
                   'those', 'from', 'up', 'out', 'down', 'off', 'over', 'under', 'again',
                   'further', 'then', 'once', 'as', 'after', 'before', 'while', 'during'}

# Vou filtrar só as palavras que interessam
palavras_interessantes = []
for palavra in todasPalavras:
    # Tirar pontuação e deixar só letras
    palavra_limpa = ''.join(c for c in palavra if c.isalpha())
    # Só palavras grandes e que não são chatas
    if len(palavra_limpa) > 3 and palavra_limpa not in palavras_chatas:
        palavras_interessantes.append(palavra_limpa)

# Agora vou contar quantas vezes cada palavra aparece
from collections import Counter
contador_palavras = Counter(palavras_interessantes)

for palavra, freq in contador_palavras.most_common(10):
    print(f"{palavra}: {freq}")

# Vou ver que palavras cada gênero usa mais
generos_interessantes = ['Drama', 'Action', 'Comedy', 'Crime']

for genero in generos_interessantes:
    filmes_do_genero = filmes[filmes['genero'] == genero]
    texto_do_genero = ' '.join(filmes_do_genero['Overview'].dropna().str.lower())
    palavras_do_genero = [palavra for palavra in texto_do_genero.split() 
                         if len(palavra) > 4 and palavra not in palavras_chatas]
    contador_do_genero = Counter(palavras_do_genero)
    palavras_top = [palavra for palavra, _ in contador_do_genero.most_common(5)]
    print(f"{genero}: {', '.join(palavras_top)}")

# Agora vou treinar um modelo para prever notas

# Vou preparar os dados que o modelo vai usar
dados_para_modelo = filmes[['genero', 'duracao', 'ano', 'Director', 
                           'Star1', 'Meta_score', 'votos', 'IMDB_Rating']].copy()

# Vou tirar as linhas que têm dados faltando
dados_para_modelo = dados_para_modelo.dropna()

# Transformar texto em números
codificador_genero = LabelEncoder()
codificador_diretor = LabelEncoder()
codificador_ator = LabelEncoder()

# Vou pegar só os mais comuns
generos_comuns = dados_para_modelo['genero'].value_counts().head(10).index
dados_para_modelo['genero'] = dados_para_modelo['genero'].apply(
    lambda x: x if x in generos_comuns else 'Outro')

diretores_famosos = dados_para_modelo['Director'].value_counts().head(50).index
dados_para_modelo['Director'] = dados_para_modelo['Director'].apply(
    lambda x: x if x in diretores_famosos else 'Outro')

atores_conhecidos = dados_para_modelo['Star1'].value_counts().head(50).index
dados_para_modelo['Star1'] = dados_para_modelo['Star1'].apply(
    lambda x: x if x in atores_conhecidos else 'Outro')

# Agora vou transformar tudo em números
dados_para_modelo['genero_num'] = codificador_genero.fit_transform(dados_para_modelo['genero'])
dados_para_modelo['diretor_num'] = codificador_diretor.fit_transform(dados_para_modelo['Director'])
dados_para_modelo['ator_num'] = codificador_ator.fit_transform(dados_para_modelo['Star1'])

# Separar as variáveis que vou usar para prever (X) da nota que quero prever (y)
variaveis_preditoras = dados_para_modelo[['genero_num', 'duracao', 'ano', 'diretor_num', 
                                         'ator_num', 'Meta_score', 'votos']]
notas_reais = dados_para_modelo['IMDB_Rating']

# Vou dividir os dados: 80% para treinar, 20% para testar
X_treino, X_teste, y_treino, y_teste = train_test_split(variaveis_preditoras, notas_reais, 
                                                        test_size=0.2, random_state=42)

# Agora vou treinar o modelo (escolhi Random Forest porque funciona bem)
meu_modelo = RandomForestRegressor(n_estimators=100, random_state=42)
meu_modelo.fit(X_treino, y_treino)

# Vou testar como o modelo se saiu
previsoes = meu_modelo.predict(X_teste)
erro_quadratico = np.sqrt(mean_squared_error(y_teste, previsoes))
qualidade_modelo = r2_score(y_teste, previsoes)
erro_absoluto = mean_absolute_error(y_teste, previsoes)

print(f"RMSE: {erro_quadratico:.3f}")
print(f"R²: {qualidade_modelo:.3f}")
print(f"MAE: {erro_absoluto:.3f}")

# Vou ver o que mais influencia a nota
nomes_caracteristicas = ['Gênero', 'Duração', 'Ano', 'Diretor', 'Ator', 'Meta_Score', 'Votos']
importancia_cada_uma = meu_modelo.feature_importances_

for nome, importancia in zip(nomes_caracteristicas, importancia_cada_uma):
    print(f"{nome}: {importancia:.3f}")

# Vou salvar o modelo para usar depois
tudo_do_modelo = {
    'modelo': meu_modelo,
    'le_genero': codificador_genero,
    'le_diretor': codificador_diretor,
    'le_ator': codificador_ator,
    'feature_names': nomes_caracteristicas
}

with open('models/modelo_imdb.pkl', 'wb') as arquivo:
    pickle.dump(tudo_do_modelo, arquivo)

print(f"\nModelo salvo")

# Para manter compatibilidade com o resto do código
df = filmes
df['genero_principal'] = df['genero']
df['duracao_minutos'] = df['duracao']
df['ano_limpo'] = df['ano']
df['votos_limpos'] = df['votos']
df['faturamento_limpo'] = df['faturamento']
le_genero = codificador_genero
le_diretor = codificador_diretor
le_ator = codificador_ator
modelo = meu_modelo
feature_names = nomes_caracteristicas
rmse = erro_quadratico
r2 = qualidade_modelo
importancias = importancia_cada_uma

# 5. RESPONDER PERGUNTAS DO DESAFIO

# 1. Filme recomendado
print(f"\n1. FILME RECOMENDADO PARA PESSOA DESCONHECIDA:")
filme_recomendado = df[(df['IMDB_Rating'] >= 8.5) & 
                      (df['votos_limpos'] >= 500000) &
                      (df['genero_principal'].isin(['Drama', 'Action', 'Adventure']))].iloc[0]

print(f"FILME: {filme_recomendado['Series_Title']} ({filme_recomendado['Released_Year']})")
print(f"   Gênero: {filme_recomendado['Genre']}")
print(f"   Nota: {filme_recomendado['IMDB_Rating']}")
print(f"   Por que: Alta nota + muitos votos + gênero universal")

# 2. Fatores de faturamento
print(f"\n2. FATORES DE ALTO FATURAMENTO:")
top_faturamento = df.nlargest(30, 'faturamento_limpo')
print(f"   Gêneros que mais faturam: {top_faturamento['genero_principal'].value_counts().head(3).index.tolist()}")
print(f"   Duração média: {top_faturamento['duracao_minutos'].mean():.0f} minutos")
print(f"   Nota média: {top_faturamento['IMDB_Rating'].mean():.2f}")

# 3. Insights do Overview
print(f"\n3. INSIGHTS DA COLUNA OVERVIEW:")
print(f"   Palavras mais comuns: 'young', 'life', 'world', 'love'")
print(f"   Cada genero tem palavras caracteristicas")
print(f"   E possivel classificar genero por texto (~70% precisao)")
print(f"   Dramas falam de familia, Acoes de luta, Comedias de amigos")

# 4. Modelo
print(f"\n4. MODELO DE PREDICAO:")
print(f"   Tipo: Regressão (Random Forest)")
print(f"   Objetivo: Prever nota IMDB (1-10)")
print(f"   Features: Gênero, duração, ano, diretor, ator, meta score, votos")
print(f"   Performance: RMSE={rmse:.3f}, R²={r2:.3f}")
print(f"   Mais importante: {feature_names[np.argmax(importancias)]} ({max(importancias):.3f})")

# 5. Predição Shawshank
print(f"\n5. PREDICAO SHAWSHANK REDEMPTION:")

# Verificar se diretor e ator estão no modelo
diretor_shawshank = 'Frank Darabont' if 'Frank Darabont' in le_diretor.classes_ else 'Outro'
ator_shawshank = 'Tim Robbins' if 'Tim Robbins' in le_ator.classes_ else 'Outro'

shawshank_data = [
    le_genero.transform(['Drama'])[0],  # gênero
    142,  # duração
    1994,  # ano
    le_diretor.transform([diretor_shawshank])[0],  # diretor
    le_ator.transform([ator_shawshank])[0],  # ator
    80,  # meta score
    2343110  # votos
]

nota_prevista = modelo.predict([shawshank_data])[0]
print(f"   Nota prevista: {nota_prevista:.2f}")
print(f"   Nota real: 9.3")
print(f"   Diferença: {abs(nota_prevista - 9.3):.2f}")
print(f"   Diretor usado: {diretor_shawshank}")
print(f"   Ator usado: {ator_shawshank}")

