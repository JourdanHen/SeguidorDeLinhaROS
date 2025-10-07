import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

def plot_and_analyze_data(file_path):
    """
    Lê um arquivo CSV de dados do seguidor de linha, plota gráficos
    e calcula o RMSE com base no erro recalculado dos sensores.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{file_path}' não encontrado.")
        return
    except Exception as e:
        print(f"Erro ao ler o arquivo '{file_path}': {e}")
        return

    # --- Definição dos pesos dos sensores ---
    sensor_weights = np.array([
         0,    # sensor_center (idx 0)
        -1,    # sensor_left1 (idx 1)
        -2,    # sensor_left2 (idx 2)
        -3,    # sensor_left3 (idx 3)
        -4,    # sensor_left4 (idx 4)
        -5,    # sensor_left5 (idx 5)
        -6,    # sensor_left6 (idx 6)
         1,    # sensor_right1 (idx 7)
         2,    # sensor_right2 (idx 8)
         3,    # sensor_right3 (idx 9)
         4,    # sensor_right4 (idx 10)
         5,    # sensor_right5 (idx 11)
         6     # sensor_right6 (idx 12)
    ])

    # --- Recalcular o erro com base nas leituras dos sensores ---
    sensor_cols = [f'sensor_{i}' for i in range(len(sensor_weights))]
    
    # Garantir que todas as colunas de sensor existem no DataFrame
    if not all(col in df.columns for col in sensor_cols):
        print("Erro: O arquivo CSV não contém todas as colunas de sensores esperadas (sensor_0 a sensor_12).")
        return

    # Mapear os pesos para as colunas do sensor e calcular a soma ponderada
    weighted_sum = df[sensor_cols].values * sensor_weights
    
    # Calcular o número de sensores ativos por linha
    active_sensors_count = df[sensor_cols].sum(axis=1).values
    
    # Recalcular o erro como a média dos pesos, com verificação de divisão por zero
    # Onde active_sensors_count é 0, o erro é 0
    with np.errstate(divide='ignore', invalid='ignore'):
        recalculated_error = np.divide(weighted_sum.sum(axis=1), active_sensors_count)
        recalculated_error[active_sensors_count == 0] = 0.0
    
    # Adicionar a nova coluna de erro ao DataFrame
    df['recalculated_error'] = recalculated_error

    # --- Ajuste do Tempo ---
    start_time_abs = df['timestamp'].iloc[0]
    df['time_relative'] = df['timestamp'] - start_time_abs
    
    end_time_abs = df['timestamp'].iloc[-1]
    duration = end_time_abs - start_time_abs

    # --- Cálculo do RMSE com o erro recalculado ---
    if 'recalculated_error' in df.columns:
        rmse = np.sqrt(np.mean(df['recalculated_error']**2))
        print(f"\n--- Análise de: {os.path.basename(file_path)} ---")
        print(f"RMSE (Root Mean Square Error): {rmse:.4f}")
        print(f"Duração da coleta: {duration:.2f} segundos ({end_time_abs:.2f}s - {start_time_abs:.2f}s)")
    else:
        print(f"Aviso: Coluna 'recalculated_error' não encontrada. RMSE não calculado.")
        rmse = None

    # --- Plotagem dos Gráficos ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f'Análise do Controlador - {os.path.basename(file_path)}\nRMSE (calculado): {rmse:.4f}', fontsize=16)

    # Gráfico 1: Erro recalculado ao longo do Tempo
    axes[0].plot(df['time_relative'], df['recalculated_error'], label='Erro Recalculado', color='blue')
    axes[0].axhline(0, color='gray', linestyle='--', linewidth=0.8)
    axes[0].set_ylabel('Erro')
    axes[0].set_title('Erro Recalculado (dos Sensores) ao Longo do Tempo')
    axes[0].legend()
    axes[0].grid(True)

    # Gráfico 2: Saída Angular (angular_z_output) ao longo do Tempo
    axes[1].plot(df['time_relative'], df['angular_z_output'], label='Velocidade Angular (rad/s)', color='red')
    axes[1].axhline(0, color='gray', linestyle='--', linewidth=0.8)
    axes[1].set_ylabel('Velocidade Angular')
    axes[1].set_title('Saída Angular (Comando do Robô)')
    axes[1].legend()
    axes[1].grid(True)

    # Gráfico 3: Leitura dos Sensores (heatmap)
    custom_sensor_order = [
        'sensor_12', 'sensor_11', 'sensor_10', 'sensor_9', 'sensor_8', 'sensor_7',
        'sensor_0',
        'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5', 'sensor_6'
    ]
    
    sensor_cols_ordered = [col for col in custom_sensor_order if col in df.columns]

    if not sensor_cols_ordered:
        print(f"Aviso: Nenhuma coluna de sensor encontrada ou a ordem personalizada está vazia em '{file_path}'.")
        axes[2].text(0.5, 0.5, "Dados de sensor indisponíveis", 
                     horizontalalignment='center', verticalalignment='center', transform=axes[2].transAxes)
    else:
        sensor_data_matrix = df[sensor_cols_ordered].values.T
        axes[2].imshow(sensor_data_matrix, aspect='auto', cmap='Greys', 
                       extent=[df['time_relative'].iloc[0], df['time_relative'].iloc[-1], -0.5, len(sensor_cols_ordered)-0.5], 
                       origin='lower', vmin=0, vmax=1)
        
        axes[2].set_yticks(np.arange(len(sensor_cols_ordered)))
        axes[2].set_yticklabels(sensor_cols_ordered)
        
    axes[2].set_xlabel('Tempo Relativo (s)')
    axes[2].set_ylabel('Sensores')
    axes[2].set_title('Atividade dos Sensores (0=Preto, 1=Branco)')
    axes[2].grid(True, which='both', axis='y', linestyle='--', linewidth=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

if __name__ == "__main__":
    print("Digite o padrão de nome de arquivo (ex: 'line_follower_data_*.csv')")
    print("Ou o nome exato do arquivo (ex: 'line_follower_data_20250617_150000.csv')")
    print("Você pode arrastar e soltar o arquivo no terminal para copiar o caminho.")
    file_pattern = input("Padrão/Nome do arquivo: ").strip()

    file_pattern = file_pattern.replace("'", "").replace('"', '')

    if os.path.isfile(file_pattern):
        files_to_process = [file_pattern]
    else:
        files_to_process = glob.glob(file_pattern)
        files_to_process.sort()
    
    if not files_to_process:
        print(f"Nenhum arquivo encontrado com o padrão: '{file_pattern}'")
    else:
        print(f"\nArquivos encontrados: {len(files_to_process)}")
        for f in files_to_process:
            print(f"- {os.path.basename(f)}")
        
        for file in files_to_process:
            plot_and_analyze_data(file)

    print("\nAnálise concluída.")