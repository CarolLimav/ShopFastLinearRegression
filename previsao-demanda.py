# Importando as bibliotecas necessárias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# --- CÓDIGO ANTIGO ---
# from sklearn.preprocessing import LabelEncoder
# +++ CÓDIGO NOVO +++
# Adicionando o StandardScaler para o escalonamento
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# Configuração para visualização
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 60)
print("SHOPFAST - ANÁLISE DE REGRESSÃO LINEAR (COM DADOS TRATADOS)")
print("=" * 60)

# =============================================
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# =============================================
# (Esta seção já era boa e foi mantida como está)
try:
    # Carregando os dados reais
    df = pd.read_csv('Vendas_semestre.txt')
    print("✅ Arquivo 'Vendas_semestre.txt' carregado com sucesso!")
except FileNotFoundError:
    print("❌ Erro: Arquivo 'Vendas_semestre.txt' não encontrado!")
    exit()

df.columns = df.columns.str.strip()
print("1. DADOS CARREGADOS")
print(f"   - Total de registros: {len(df)}")
df['data'] = pd.to_datetime(df['data'], errors='coerce')
df.dropna(subset=['data'], inplace=True)
for col in ['quantidade_vendida', 'preco_unitario', 'temperatura_media', 'humidade_media', 'feedback_cliente']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df.dropna(inplace=True)
print(f"✅ Dados limpos: {len(df)} registros válidos")


# =============================================
# 2. ANÁLISE EXPLORATÓRIA DOS DADOS
# =============================================
# (Seção mantida para análise inicial)
print("\n" + "=" * 60)
print("2. ANÁLISE EXPLORATÓRIA DOS DADOS")
print("=" * 60)
print("\nEstatísticas da Quantidade Vendida:")
print(df['quantidade_vendida'].describe())


# +++ CÓDIGO NOVO (PASSO 1 de 3) +++
# =======================================================
# NOVA SEÇÃO: ENGENHARIA DE FEATURES A PARTIR DA DATA
# Objetivo: Extrair informações de sazonalidade da coluna 'data'.
# =======================================================
print("\n" + "=" * 60)
print("✨ 2.1. ENGENHARIA DE FEATURES DE DATA")
print("=" * 60)
print("   - Criando novas colunas para capturar sazonalidade...")
df['mes'] = df['data'].dt.month
df['semana_do_ano'] = df['data'].dt.isocalendar().week.astype(int)
df['eh_fim_de_semana'] = (df['data'].dt.dayofweek >= 5).astype(int) # 1 se for Sábado/Domingo

print("   - ✅ Novas features criadas: 'mes', 'semana_do_ano', 'eh_fim_de_semana'")
print("   - Amostra das novas features:")
print(df[['data', 'mes', 'semana_do_ano', 'eh_fim_de_semana']].head())


# =============================================
# 3. PREPARAÇÃO DOS DADOS PARA MODELAGEM
# =============================================
print("\n" + "=" * 60)
print("3. PREPARAÇÃO DOS DADOS PARA MODELAGEM")
print("=" * 60)

# Criando cópia para modelagem
df_model = df.copy()

# +++ CÓDIGO NOVO (PASSO 2 de 3) - O AJUSTE MAIS CRÍTICO +++
# Substituindo o LabelEncoder pelo método correto para Regressão Linear.
# --------------------------------------------------------------------

# --- CÓDIGO ANTIGO (Com LabelEncoder, que confunde a Regressão Linear) ---
# # Encoding das variáveis categóricas
# le_categoria = LabelEncoder()
# le_promocao = LabelEncoder()
# le_dia_semana = LabelEncoder()
# df_model['categoria_encoded'] = le_categoria.fit_transform(df_model['categoria'])
# df_model['promocao_encoded'] = le_promocao.fit_transform(df_model['promocao'])
# df_model['dia_semana_encoded'] = le_dia_semana.fit_transform(df_model['dia_da_semana'])
# print("❌ Encoding antigo (LabelEncoder) não será mais usado.")

# +++ CÓDIGO NOVO (Com One-Hot Encoding via get_dummies) +++
print("✨ Aplicando One-Hot Encoding (a forma correta para este modelo)...")
df_model = pd.get_dummies(df_model, columns=['categoria', 'promocao', 'dia_da_semana'], drop_first=True)
print("   - ✅ Novas colunas de categorias criadas (ex: 'categoria_Roupas').")


# --- CÓDIGO ANTIGO ---
# # Selecionando features para o modelo (seguindo o conceito de regressão múltipla do slide)
# features = ['preco_unitario', 'promocao_encoded', 'temperatura_media',
#             'humidade_media', 'dia_semana_encoded', 'feedback_cliente', 'categoria_encoded']

# +++ CÓDIGO NOVO (Lista de features dinâmica) +++
# Seleciona todas as colunas como features, exceto as que não devem entrar no modelo.
features = [col for col in df_model.columns if col not in ['data', 'produto_id', 'quantidade_vendida']]


X = df_model[features]
y = df_model['quantidade_vendida']

print(f"\n✅ Features selecionadas para o modelo ({len(features)}):")
print(features)


# =============================================
# 4. ANÁLISE DE CORRELAÇÃO
# =============================================
# (Mantido como está, mas agora será mais útil com as features corretas)
print("\n" + "=" * 60)
print("4. ANÁLISE DE CORRELAÇÃO")
print("=" * 60)
correlation_data = df_model[features + ['quantidade_vendida']]
correlation_matrix = correlation_data.corr()
print("Correlação das variáveis com Quantidade Vendida:")
print(correlation_matrix['quantidade_vendida'].sort_values(key=abs, ascending=False).drop('quantidade_vendida'))


# =============================================
# 5. DIVISÃO DOS DADOS E MODELAGEM
# =============================================
print("\n" + "=" * 60)
print("5. TREINAMENTO DO MODELO - REGRESSÃO LINEAR MÚLTIPLA")
print("=" * 60)

# --- CÓDIGO ANTIGO ---
# # Dividindo os dados (80% treino, 20% teste)
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,
#                                                     stratify=df_model['categoria'])

# +++ CÓDIGO NOVO (Sem stratify, pois a coluna original 'categoria' não existe mais) +++
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# +++ CÓDIGO NOVO (PASSO 3 de 3) - Escalonamento de Features +++
# =================================================================
# Objetivo: Padronizar a escala das features numéricas para que o
# modelo não dê peso indevido a variáveis com números grandes.
# =================================================================
print("\n✨ Escalonando as features numéricas...")
numeric_features_to_scale = [
    'preco_unitario', 'temperatura_media', 'humidade_media',
    'feedback_cliente', 'mes', 'semana_do_ano'
]
scaler = StandardScaler()
X_train[numeric_features_to_scale] = scaler.fit_transform(X_train[numeric_features_to_scale])
X_test[numeric_features_to_scale] = scaler.transform(X_test[numeric_features_to_scale])
print("   - ✅ Features numéricas escalonadas com sucesso!")


print(f"\n✅ Divisão dos dados concluída:")
print(f"   - Dados de treino: {len(X_train)} amostras")
print(f"   - Dados de teste: {len(X_test)} amostras")


# Criando e treinando o modelo de Regressão Linear
model = LinearRegression()
model.fit(X_train, y_train)

print("\n✅ Modelo de Regressão Linear Múltipla treinado com dados tratados!")

# O resto do seu código (avaliação, visualização e relatório) pode ser mantido
# exatamente como estava. Ele irá agora rodar com os dados melhorados e
# gerar resultados e gráficos muito mais precisos e úteis!

# =============================================
# 6. AVALIAÇÃO DO MODELO
# =============================================
# (Esta seção não precisa de alteração)
print("\n" + "=" * 60)
print("6. AVALIAÇÃO DO MODELO (COM DADOS TRATADOS)")
print("=" * 60)
y_pred_test = model.predict(X_test)
r2_test = r2_score(y_test, y_pred_test)
mae_test = mean_absolute_error(y_test, y_pred_test)
print("📈 MÉTRICAS DE DESEMPENHO NO TESTE:")
print(f"   • R² (Coeficiente de Determinação): {r2_test:.4f} ({r2_test * 100:.2f}%)")
print(f"   • MAE (Mean Absolute Error): {mae_test:.2f} unidades")


# =============================================
# 7. ANÁLISE DE IMPORTÂNCIA DAS VARIÁVEIS
# =============================================
# (Agora esta análise será muito mais confiável)
print("\n" + "=" * 60)
print("7. IMPORTÂNCIA DAS VARIÁVEIS (COM DADOS TRATADOS)")
print("=" * 60)
feature_importance = pd.DataFrame({'Variável': X_train.columns, 'Coeficiente': model.coef_})
feature_importance['Importância_Abs'] = feature_importance['Coeficiente'].abs()
feature_importance = feature_importance.sort_values('Importância_Abs', ascending=False)
print("🔍 RANKING DE IMPORTÂNCIA (agora mais preciso):")
print(feature_importance)


# =============================================
# 10. VISUALIZAÇÕES
# =============================================
# (O código do gráfico não muda, mas o resultado visual será muito melhor)
print("\n" + "=" * 60)
print("9. GERANDO VISUALIZAÇÕES (COM DADOS TRATADOS)")
print("=" * 60)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('ShopFast - Análise do Modelo com DADOS TRATADOS', fontsize=16, fontweight='bold')
# ... (o restante do seu código de plotagem pode ser colado aqui sem alterações)
# 1. Valores Reais vs Preditos
axes[0, 0].scatter(y_test, y_pred_test, alpha=0.6, color='blue', edgecolors='darkblue', linewidth=0.5)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Linha Perfeita')
axes[0, 0].set_xlabel('Quantidade Real'); axes[0, 0].set_ylabel('Quantidade Predita')
axes[0, 0].set_title(f'Reais vs Preditos (R² = {r2_test:.3f})'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)
# 2. Análise de Resíduos
residuos = y_test - y_pred_test
axes[0, 1].scatter(y_pred_test, residuos, alpha=0.6, color='green', edgecolors='darkgreen', linewidth=0.5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2, label='Linha Zero')
axes[0, 1].set_xlabel('Valores Preditos'); axes[0, 1].set_ylabel('Resíduos (Real - Predito)')
axes[0, 1].set_title('Análise de Resíduos'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)
# 3. Importância das Features
colors = ['red' if coef < 0 else 'blue' for coef in feature_importance['Coeficiente']]
axes[1, 0].barh(feature_importance['Variável'], feature_importance['Coeficiente'], color=colors, alpha=0.7, edgecolor='black')
axes[1, 0].set_xlabel('Coeficiente'); axes[1, 0].set_title('Impacto das Variáveis (Coeficientes)')
axes[1, 0].axvline(x=0, color='black', linestyle='-', alpha=0.5); axes[1, 0].grid(True, alpha=0.3)
# 4. Distribuição dos Erros
axes[1, 1].hist(residuos, bins=30, alpha=0.7, color='orange', edgecolor='black')
axes[1, 1].axvline(residuos.mean(), color='red', linestyle='--', linewidth=2, label=f'Média: {residuos.mean():.2f}')
axes[1, 1].set_xlabel('Resíduos'); axes[1, 1].set_ylabel('Frequência')
axes[1, 1].set_title('Distribuição dos Erros'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
print("✅ Gráficos gerados com sucesso!")
# =============================================
# 11. RELATÓRIO FINAL E RECOMENDAÇÕES
# =============================================

print("\n" + "=" * 60)
print("10. RELATÓRIO FINAL PARA A SHOPFAST")
print("=" * 60)

print("\n🎯 RESUMO EXECUTIVO:")
print(f"   • Modelo treinado com {len(df)} registros de vendas")
print(f"   • Capacidade preditiva: {r2_test * 100:.1f}% (R²)")
print(f"   • Erro médio: {mae_test:.1f} unidades (MAE)")
print(f"   • Erro percentual: {mae_test:.1f}% (MAPE)")

print(f"\n🔑 PRINCIPAIS DESCOBERTAS:")
top_3_features = feature_importance.head(3)
for idx, (_, row) in enumerate(top_3_features.iterrows(), 1):
    direction = "positivamente" if row['Coeficiente'] > 0 else "negativamente"
    print(f"   {idx}. {row['Variável'].replace('_', ' ').title()} impacta {direction} as vendas")

print(f"\n💼 RECOMENDAÇÕES ESTRATÉGICAS:")
if 'promocao_encoded' in top_3_features['Variável'].values:
    print("   • Investir em estratégias promocionais - alto impacto nas vendas")

if 'feedback_cliente' in top_3_features['Variável'].values:
    print("   • Focar na qualidade dos produtos - feedback impacta diretamente as vendas")

if 'preco_unitario' in top_3_features['Variável'].values:
    preco_coef = feature_importance[feature_importance['Variável'] == 'preco_unitario']['Coeficiente'].iloc[0]
    if preco_coef < 0:
        print("   • Considerar estratégias de preço competitivo - preços altos reduzem vendas")
    else:
        print("   • Produtos premium têm boa aceitação - manter foco em qualidade")

print(f"\n📊 APLICAÇÃO DO MODELO:")
print("   1. Colete dados das variáveis de entrada")
print("   2. Aplique o encoding conforme mostrado acima")
print("   3. Use a fórmula de regressão múltipla para previsão")
print("   4. Monitore o desempenho periodicamente")

print(f"\n⚠️  LIMITAÇÕES:")
print(f"   • Modelo explica {r2_test * 100:.1f}% da variação - considere incluir mais variáveis")
print("   • Baseado em dados históricos - monitorar mudanças no mercado")
print("   • Assumir linearidade entre variáveis - verificar periodicamente")

if r2_test >= 0.7:
    status = "APROVADO PARA USO EM PRODUÇÃO ✅"
elif r2_test >= 0.5:
    status = "APROVADO COM MONITORAMENTO ⚠️"
else:
    status = "NECESSITA MELHORIA ANTES DO USO ❌"

print(f"\n🏁 STATUS FINAL: {status}")

print("\n" + "=" * 60)
print("ANÁLISE CONCLUÍDA - MODELO PRONTO PARA A SHOPFAST!")
print("=" * 60)