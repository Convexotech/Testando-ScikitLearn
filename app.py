import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Configuração inicial da página
st.set_page_config(
    page_title="Previsão de Vendas | ML",
    page_icon="📈",
    layout="wide"
)

def carregar_e_validar_dados(arquivo_upload) -> pd.DataFrame | None:
    """Lê o CSV enviado e valida se contém as colunas obrigatórias."""
    try:
        df = pd.read_csv(arquivo_upload)
        # Padroniza os nomes das colunas para evitar erros de caixa alta/espaços
        df.columns = [col.strip().lower() for col in df.columns]
        
        colunas_esperadas = {'vendas', 'mes'}
        if not colunas_esperadas.issubset(set(df.columns)):
            st.error("Erro de estrutura: O CSV deve conter obrigatoriamente as colunas 'vendas' e 'mes'.")
            return None
            
        # Garante que os dados sejam numéricos e remove linhas vazias
        df = df[['mes', 'vendas']].dropna()
        df['mes'] = pd.to_numeric(df['mes'])
        df['vendas'] = pd.to_numeric(df['vendas'])
        return df.sort_values(by='mes')
        
    except Exception as e:
        st.error(f"Falha ao processar o arquivo: {e}")
        return None

def treinar_modelo(df: pd.DataFrame):
    """Treina um modelo de Regressão Linear simples e retorna o modelo e o score R²."""
    X = df[['mes']].values  # Feature (Matriz 2D exigida pelo scikit-learn)
    y = df['vendas'].values # Target (Vetor 1D)
    
    modelo = LinearRegression()
    modelo.fit(X, y)
    
    previsoes_treino = modelo.predict(X)
    score_r2 = r2_score(y, previsoes_treino)
    
    return modelo, score_r2

def main():
    st.title("📈 Sistema Preditivo de Vendas")
    st.markdown("Faça o upload do histórico de vendas em CSV para treinar o modelo e projetar resultados futuros.")

    # Barra lateral para upload e download de modelo de exemplo
    with st.sidebar:
        st.header("1. Entrada de Dados")
        arquivo_csv = st.file_uploader("Selecione o arquivo CSV", type=["csv"])
        
        st.divider()
        st.markdown("**Precisa de um arquivo de teste?**")
        csv_exemplo = "vendas,mes\n100,1\n200,2\n300,3\n400,4\n500,5\n600,6\n700,7\n800,8"
        st.download_button(
            label="📥 Baixar CSV de Exemplo",
            data=csv_exemplo,
            file_name="vendas_exemplo.csv",
            mime="text/csv"
        )

    if arquivo_csv is not None:
        df = carregar_e_validar_dados(arquivo_csv)
        
        if df is not None and len(df) >= 2:
            # Treinamento do modelo
            modelo, r2 = treinar_modelo(df)
            
            # Layout em colunas para métricas e dados
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.subheader("Dados Históricos")
                st.dataframe(df, use_container_width=True, hide_index=True)
                
                st.metric(
                    label="Acurácia do Modelo (R²)", 
                    value=f"{r2 * 100:.2f}%",
                    help="Indica o quanto a linha de tendência explica a variação das vendas."
                )

            with col2:
                st.subheader("2. Simulador de Previsão")
                ultimo_mes = int(df['mes'].max())
                
                mes_alvo = st.number_input(
                    "Informe o número do mês futuro para previsão:",
                    min_value=1,
                    max_value=120,
                    value=ultimo_mes + 1,
                    step=1
                )
                
                # Realiza a previsão para o mês selecionado
                entrada_predicao = np.array([[mes_alvo]])
                venda_prevista = modelo.predict(entrada_predicao)[0]
                
                st.success(f"### Previsão para o Mês {mes_alvo}: **R$ {venda_prevista:,.2f}**")
                
                # Prepara dados para visualização gráfica (Histórico + Projeção até o mês alvo)
                meses_projecao = np.arange(df['mes'].min(), max(ultimo_mes, mes_alvo) + 1).reshape(-1, 1)
                vendas_projetadas = modelo.predict(meses_projecao)
                
                df_grafico = pd.DataFrame({
                    'Mês': meses_projecao.flatten(),
                    'Tendência / Previsão (R$)': vendas_projetadas
                }).set_index('Mês')
                
                # Adiciona os valores reais ao DataFrame do gráfico para comparação
                df_reais = df.set_index('mes')['vendas'].rename('Vendas Reais (R$)')
                df_grafico = df_grafico.join(df_reais)
                
                st.line_chart(df_grafico, color=["#00D4FF", "#FF4B4B"])
                
        elif df is not None:
            st.warning("O arquivo precisa ter pelo menos 2 registros para traçar uma linha de tendência.")
    else:
        st.info("👈 Aguardando o upload do arquivo CSV na barra lateral para iniciar.")

if __name__ == "__main__":
    main()