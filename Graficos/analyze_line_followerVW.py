import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

plt.style.use("seaborn-v0_8")  # estilo mais moderno e limpo

def plot_and_analyze_data(file_path):
    """
    Lê um arquivo CSV de dados do seguidor de linha, plota gráficos
    (erro, angular, linear, sensores) e calcula o RMSE do erro recalculado
    + velocidade média linear.

    Comportamento especial: quando nenhum sensor está ativo, o erro assume
    0, 6 ou -6 dependendo do último sensor ativo e mantém esse valor até
    voltar a ter sensor ativo.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Erro: Arquivo '{file_path}' não encontrado.")
        return
    except Exception as e:
        print(f"Erro ao ler o arquivo '{file_path}': {e}")
        return

    # --- Pesos dos sensores ---
    sensor_weights = np.array([
         0, -1, -2, -3, -4, -5, -6,   # sensor_0 .. sensor_6
         1,  2,  3,  4,  5,  6        # sensor_7 .. sensor_12
    ])

    # --- Colunas de sensor esperadas ---
    sensor_cols = [f'sensor_{i}' for i in range(len(sensor_weights))]
    if not all(col in df.columns for col in sensor_cols):
        print("Erro: O arquivo CSV não contém todas as colunas de sensores esperadas (sensor_0 a sensor_12).")
        return

    # --- Recalcular o erro, com lógica especial quando nenhum sensor estiver ativo ---
    n = len(df)
    recalculated_error = np.zeros(n, dtype=float)

    # manter um "last_special" que vai valer 0/6/-6 conforme último sensor ativo
    last_special = 0.0  # default se nunca houver sensor ativo antes
    # percorre linha a linha
    for i, row in enumerate(df[sensor_cols].values):
        # tratar como ativo quando > 0.5 (suporta floats)
        active_mask = row > 0.5
        active_count = active_mask.sum()

        if active_count > 0:
            # calcula erro padrão (soma ponderada / número de sensores ativos)
            weighted_sum_i = (row * sensor_weights).sum()
            recalculated_value = weighted_sum_i / active_count
            recalculated_error[i] = recalculated_value

            # atualiza last_special conforme o último sensor ativo nessa linha
            last_active_indices = np.where(active_mask)[0]
            if len(last_active_indices) > 0:
                last_sensor = int(last_active_indices[-1])  # índice do último ativo
                if last_sensor == 0:
                    last_special = 0.0
                elif 1 <= last_sensor <= 6:
                    last_special = -6.0
                elif 7 <= last_sensor <= 12:
                    last_special = 6.0
                else:
                    last_special = 0.0
        else:
            # nenhum sensor ativo: usa o last_special (congela até voltar)
            recalculated_error[i] = last_special

    df['recalculated_error'] = recalculated_error

    # --- Ajuste do tempo relativo ---
    start_time_abs = df['timestamp'].iloc[0]
    df['time_relative'] = df['timestamp'] - start_time_abs
    end_time_abs = df['timestamp'].iloc[-1]
    duration = end_time_abs - start_time_abs

    # --- Cálculo do RMSE ---
    rmse = np.sqrt(np.mean(df['recalculated_error']**2))

    # --- Velocidade média linear ---
    if 'linear_x_output' in df.columns:
        mean_linear_speed = df['linear_x_output'].mean()
    else:
        mean_linear_speed = None

    # --- Prints da análise ---
    print(f"\n--- Análise de: {os.path.basename(file_path)} ---")
    print(f"RMSE (Root Mean Square Error): {rmse:.4f}")
    print(f"Duração da coleta: {duration:.2f} segundos ({end_time_abs:.2f}s - {start_time_abs:.2f}s)")
    if mean_linear_speed is not None:
        print(f"Velocidade linear média: {mean_linear_speed:.4f} m/s")

    # --- Plotagem dos gráficos ---
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)
    fig.suptitle(
        f'Análise do Controlador - {os.path.basename(file_path)}\n'
        f'RMSE (calculado): {rmse:.4f}',
        fontsize=16, weight="bold"
    )

    # Gráfico 1: Erro recalculado
    axes[0].plot(df['time_relative'], df['recalculated_error'],
                 label='Erro Recalculado', color='navy', linewidth=2)
    axes[0].axhline(0, color='gray', linestyle='--', linewidth=1)
    axes[0].set_ylabel('Erro', fontsize=12)
    axes[0].set_title('Erro Recalculado ao Longo do Tempo', fontsize=13, weight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Gráfico 2: Velocidade Angular
    if 'angular_z_output' in df.columns:
        axes[1].plot(df['time_relative'], df['angular_z_output'],
                     label='Velocidade Angular (rad/s)', color='darkred', linewidth=2)
        axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
        axes[1].set_ylabel('Angular (rad/s)', fontsize=12)
        axes[1].set_title('Saída Angular do Robô', fontsize=13, weight="bold")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.6)
    else:
        axes[1].text(0.5, 0.5, "Coluna 'angular_z_output' não encontrada",
                     ha='center', va='center', fontsize=12, color="red",
                     transform=axes[1].transAxes)
        axes[1].set_axis_off()

    # Gráfico 3: Velocidade Linear
    if 'linear_x_output' in df.columns:
        axes[2].plot(df['time_relative'], df['linear_x_output'],
                     label='Velocidade Linear (m/s)', color='darkgreen', linewidth=2)
        axes[2].axhline(0, color='gray', linestyle='--', linewidth=1)
        axes[2].set_ylabel('Linear (m/s)', fontsize=12)
        title_linear = 'Saída Linear do Robô'
        if mean_linear_speed is not None:
            title_linear += f' (Média: {mean_linear_speed:.3f} m/s)'
        axes[2].set_title(title_linear, fontsize=13, weight="bold")
        axes[2].legend()
        axes[2].grid(True, linestyle="--", alpha=0.6)
    else:
        axes[2].text(0.5, 0.5, "Coluna 'linear_x_output' não encontrada",
                     ha='center', va='center', fontsize=12, color="red",
                     transform=axes[2].transAxes)
        axes[2].set_axis_off()

    # Gráfico 4: Atividade dos Sensores (preto = inativo, branco = ativo)
    custom_sensor_order = [
        'sensor_12','sensor_11','sensor_10','sensor_9','sensor_8','sensor_7',
        'sensor_0',
        'sensor_1','sensor_2','sensor_3','sensor_4','sensor_5','sensor_6'
    ]
    sensor_cols_ordered = [col for col in custom_sensor_order if col in df.columns]

    if sensor_cols_ordered:
        sensor_data_matrix = df[sensor_cols_ordered].values.T
        im = axes[3].imshow(sensor_data_matrix, aspect='auto', cmap='gray',
                            extent=[df['time_relative'].iloc[0], df['time_relative'].iloc[-1],
                                    -0.5, len(sensor_cols_ordered)-0.5],
                            origin='lower', vmin=0, vmax=1)
        axes[3].set_yticks(np.arange(len(sensor_cols_ordered)))
        axes[3].set_yticklabels(sensor_cols_ordered)
        axes[3].set_xlabel('Tempo Relativo (s)', fontsize=12)
        axes[3].set_ylabel('Sensores', fontsize=12)
        axes[3].set_title('Atividade dos Sensores (0=Preto, 1=Branco)', fontsize=13, weight="bold")
        axes[3].grid(False)
    else:
        axes[3].text(0.5, 0.5, "Dados de sensor indisponíveis",
                     ha='center', va='center', transform=axes[3].transAxes)
        axes[3].set_axis_off()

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
