# Projeto de Previsão de Demanda para a ShopFast

## 🎯 Objetivo do Projeto

Este projeto foi desenvolvido como parte da disciplina de Inteligência Artificial do IFBA, com o objetivo de resolver um problema real de negócio: a gestão de estoque da empresa de e-commerce **ShopFast**.

A ShopFast estava enfrentando desafios com excesso e falta de produtos em seu estoque, impactando negativamente as vendas e a satisfação do cliente. Nosso objetivo foi construir um modelo de Machine Learning capaz de prever a demanda de produtos com base em dados históricos e fatores externos.

## 💡 O Problema de Negócio

A ineficiência na gestão de estoque da ShopFast era causada por uma falta de ferramentas de previsão de demanda. A empresa precisava de um sistema que, com base em dados de vendas, fatores climáticos, sazonalidade e promoções, pudesse prever a quantidade de produtos que seriam vendidos.

A solução deveria servir para:
* Otimizar o processo de compra e armazenamento.
* Minimizar perdas por excesso de estoque.
* Evitar a insatisfação do cliente por falta de produto.

## 🛠️ Metodologia e Solução Técnica

Para resolver este problema, aplicamos um modelo de **Regressão Linear Múltipla** utilizando a biblioteca `scikit-learn` em Python. A metodologia seguiu as seguintes etapas-chave:

1.  **Carregamento e Pré-processamento dos Dados**: Os dados históricos de vendas foram lidos a partir do arquivo `Vendas_semestre.txt`.
2.  **Engenharia de Features**: Novas variáveis (como `mês`, `semana_do_ano` e `é_fim_de_semana`) foram criadas a partir da data para capturar a sazonalidade.
3.  **Tratamento de Variáveis Categóricas**: Utilização do **One-Hot Encoding** para converter variáveis de texto (ex: `categoria`) em um formato numérico que o modelo de regressão pode interpretar corretamente.
4.  **Escalonamento de Dados**: Aplicação do `StandardScaler` para padronizar a escala de variáveis numéricas, garantindo que nenhuma delas tivesse um peso indevido na análise do modelo.
5.  **Treinamento e Validação**: O conjunto de dados foi dividido em 80% para treino e 20% para teste, permitindo a validação do modelo com dados que ele nunca havia visto.
6.  **Análise de Desempenho**: O modelo foi avaliado utilizando métricas como o R-quadrado (R²) e o Erro Absoluto Médio (MAE).

## 📊 Principais Descobertas e Resultados

A análise e o modelo geraram insights valiosos para a ShopFast:

* **R² de 58.1%**: O modelo consegue explicar 58,1% da variação na quantidade vendida, indicando que é uma ferramenta robusta para a previsão.
* **Fatores-Chave de Venda**: O modelo identificou que a **categoria do produto** (`Utensílios` e `Roupas`) é o fator mais importante para a demanda, seguido pela **sazonalidade** (`semana_do_ano`) e pelo **preço**.
* **Recomendações de Estoque**: Com base nas previsões, foi possível gerar recomendações de estoque por categoria, incluindo uma margem de segurança para evitar desabastecimento.
* **Análise de Cenários**: O modelo permite simular o impacto de mudanças de preço ou promoções, ajudando a ShopFast a tomar decisões estratégicas antes de implementá-las.

## 🚀 Como Usar o Projeto

O código deste projeto é modular e pode ser replicado. Para utilizá-lo:

1.  Clone este repositório.
2.  Tenha o arquivo `Vendas_semestre.txt` na mesma pasta.
3.  Instale as bibliotecas necessárias: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.
4.  Execute o script Python.

O resultado será um conjunto de análises, gráficos de avaliação do modelo e um relatório final com previsões e recomendações estratégicas.


**Curso:** Análise e Desenvolvimento de Sistemas

**Disciplina:** INF032 – Inteligência Artificial

**Instituição:** IFBA – Instituto Federal da Bahia

**Professor:** Marcelo Vera Cruz Diniz

**Data:** 18 de julho de 2025
