# 📈 Sistema Preditivo de Vendas com Machine Learning

Aplicação web interativa desenvolvida em **Python** e **Streamlit** para realizar previsão de vendas a partir do upload de um arquivo CSV histórico, utilizando **Regressão Linear** (`scikit-learn`), **Pandas** e **NumPy**.

## 🎯 Funcionalidades

- **Upload de CSV:** Carregamento de dados históricos com validação automática das colunas `vendas` e `mes`.
- **CSV de Exemplo Integrado:** Botão na barra lateral para baixar um arquivo modelo pronto para testes.
- **Treinamento em Tempo Real:** Ajuste de modelo de Regressão Linear com cálculo da métrica de aderência **$R^2$**.
- **Simulador de Projeção:** Entrada do mês alvo para estimar o valor previsto de vendas.
- **Visualização Gráfica:** Gráfico comparativo entre vendas reais históricas e a linha de tendência/projeção.

## 🗂️ Estrutura do Projeto

```text
previsao-vendas/
├── app.py           # Código principal da aplicação Streamlit
├── requirements.txt # Dependências do projeto
└── README.md        # Documentação do projeto