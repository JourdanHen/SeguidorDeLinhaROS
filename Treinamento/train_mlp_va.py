import pandas as pd
import numpy as np
import glob
import os
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_mlp_controller(csv_files):
    """
    Treina um Perceptron Multicamadas usando os dados de um ou mais arquivos CSV.
    """
    print("--- Iniciando o processo de treinamento do MLP ---")
    
    # --- Passo 1: Carregar e combinar os dados ---
    all_data = pd.DataFrame()
    for file in csv_files:
        try:
            df = pd.read_csv(file)
            all_data = pd.concat([all_data, df], ignore_index=True)
        except Exception as e:
            print(f"Erro ao carregar o arquivo {file}: {e}")
    
    if all_data.empty:
        print("Nenhum dado válido para treinamento. Verifique o caminho dos arquivos.")
        return None
    
    print(f"Total de amostras de dados coletadas: {len(all_data)}")
    
    # --- Passo 2: Preparar os dados (entradas X e saída y) ---
    # As entradas (X) são as leituras dos 13 sensores e o erro calculado.
    # A saída (y) é a velocidade angular.
    sensor_cols = [f'sensor_{i}' for i in range(13)]
    
    # A coluna de erro no seu CSV gerado pelo PID é 'error'.
    # A entrada X será a combinação das colunas de sensores e a coluna 'error'.
    input_features = sensor_cols + ['error']
    target_output = 'angular_z_output'
    
    if not all(feature in all_data.columns for feature in input_features):
        print("Erro: O cabeçalho do CSV não corresponde às colunas esperadas para o treinamento.")
        print(f"Colunas necessárias: {input_features}")
        return None

    X = all_data[input_features]
    y = all_data[target_output]
    
    # --- Passo 3: Dividir os dados em conjuntos de treinamento e teste ---
    # 80% dos dados para treinamento e 20% para teste.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Amostras de treinamento: {len(X_train)}")
    print(f"Amostras de teste: {len(X_test)}")
    
    # --- Passo 4: Definir o modelo do Perceptron Multicamadas ---
    # hidden_layer_sizes: Uma tupla que define a arquitetura das camadas ocultas.
    # Exemplo: (100, 50) significa 2 camadas ocultas, com 100 e 50 neurônios, respectivamente.
    # activation: A função de ativação para as camadas ocultas. 'relu' é uma ótima escolha padrão.
    # solver: O algoritmo de otimização. 'adam' é uma escolha robusta e eficiente.
    # max_iter: O número máximo de épocas de treinamento. Ajuste conforme necessário.
    print("\nDefinindo a arquitetura da rede neural...")
    mlp_model = MLPRegressor(
        hidden_layer_sizes=(100, 50), # Exemplo de arquitetura
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        verbose=True # Exibe o progresso do treinamento
    )
    
    # --- Passo 5: Treinar o modelo ---
    print("\nTreinando o modelo...")
    mlp_model.fit(X_train, y_train)
    
    # --- Passo 6: Avaliar o desempenho do modelo ---
    print("\nAvaliando o desempenho do modelo nos dados de teste...")
    y_pred = mlp_model.predict(X_test)
    
    # R-squared (R²): mede o quão bem o modelo se ajusta aos dados. 1.0 é um ajuste perfeito.
    r2 = r2_score(y_test, y_pred)
    
    # Erro Quadrático Médio (MSE): a média dos quadrados dos erros. Menor é melhor.
    mse = mean_squared_error(y_test, y_pred)
    
    # Raiz do Erro Quadrático Médio (RMSE): a raiz quadrada do MSE, na mesma unidade da saída.
    rmse = np.sqrt(mse)
    
    print(f"R-squared (R²): {r2:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    
    # --- Passo 7: Salvar o modelo treinado ---
    model_filename = 'mlp_line_follower.joblib'
    joblib.dump(mlp_model, model_filename)
    print(f"\nModelo treinado salvo como '{model_filename}'")
    
    return mlp_model

if __name__ == "__main__":
    # Encontrar todos os arquivos CSV gerados pelo seu nó PID
    log_directory = os.getcwd() # Assume que os arquivos CSV estão na pasta atual
    files = glob.glob(os.path.join(log_directory, 'line_follower_data_*.csv'))
    
    if not files:
        print("Erro: Nenhum arquivo CSV 'line_follower_data_*.csv' encontrado na pasta atual.")
    else:
        # Chama a função principal de treinamento
        trained_model = train_mlp_controller(files)