import pandas as pd
import numpy as np
import glob
import os
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_mlp_dual_output(csv_files):
    """
    Treina um Perceptron Multicamadas (MLP) para prever simultaneamente
    as saídas linear e angular de um robô seguidor de linha.
    """
    print("\n--- Iniciando o processo de treinamento do MLP (saídas linear e angular) ---")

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

    print(f"Total de amostras coletadas: {len(all_data)}")

    # --- Passo 2: Preparar entradas (X) e saídas (y) ---
    sensor_cols = [f'sensor_{i}' for i in range(13)]
    input_features = sensor_cols + ['error']
    output_features = ['angular_z_output', 'linear_x_output']

    # Verifica se as colunas existem
    missing_inputs = [c for c in input_features if c not in all_data.columns]
    missing_outputs = [c for c in output_features if c not in all_data.columns]
    if missing_inputs or missing_outputs:
        print("Erro: Colunas ausentes no CSV.")
        print(f"Faltando entradas: {missing_inputs}")
        print(f"Faltando saídas: {missing_outputs}")
        return None

    X = all_data[input_features]
    y = all_data[output_features]  # duas colunas -> saída multivariada

    # --- Passo 3: Dividir os dados ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Amostras de treinamento: {len(X_train)}")
    print(f"Amostras de teste: {len(X_test)}")

    # --- Passo 4: Definir o modelo ---
    print("\nDefinindo a arquitetura da rede neural...")
    mlp_model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),  # mais camadas e neurônios por ser 2 saídas
        activation='relu',
        solver='adam',
        max_iter=800,
        random_state=42,
        verbose=True
    )

    # --- Passo 5: Treinar o modelo ---
    print("\nTreinando o modelo...")
    mlp_model.fit(X_train, y_train)

    # --- Passo 6: Avaliar desempenho ---
    print("\nAvaliando o modelo nos dados de teste...")
    y_pred = mlp_model.predict(X_test)

    # Separar previsões
    y_pred_df = pd.DataFrame(y_pred, columns=output_features)
    
    # Avaliação separada para cada saída
    for out in output_features:
        r2 = r2_score(y_test[out], y_pred_df[out])
        mse = mean_squared_error(y_test[out], y_pred_df[out])
        rmse = np.sqrt(mse)
        print(f"\n--- Desempenho para {out} ---")
        print(f"R²: {r2:.4f}")
        print(f"MSE: {mse:.6f}")
        print(f"RMSE: {rmse:.6f}")

    # --- Passo 7: Salvar o modelo ---
    model_filename = 'mlp_line_follower_dual_output.joblib'
    joblib.dump(mlp_model, model_filename)
    print(f"\nModelo treinado salvo como '{model_filename}'")

    return mlp_model

if __name__ == "__main__":
    # Procurar os arquivos de log do seguidor de linha
    log_directory = os.getcwd()
    files = glob.glob(os.path.join(log_directory, 'line_follower_multi_pid_*.csv'))

    if not files:
        print("Erro: Nenhum arquivo CSV 'line_follower_multi_pid_*.csv' encontrado na pasta atual.")
    else:
        trained_model = train_mlp_dual_output(files)
