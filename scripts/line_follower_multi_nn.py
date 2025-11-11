#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray, Float64
import joblib
import os
import numpy as np
import csv
import time
import math

# --- Captura de tecla sem bloqueio ---
import sys
import select
import termios
import tty
# --------------------------------------

class LineFollowerNNDual:
    def __init__(self):
        rospy.init_node('line_follower_nn_dual', anonymous=True)

        # --- Carregar o modelo treinado ---
        try:
            model_path = os.path.join(os.path.dirname(__file__), 'mlp_line_follower_dual_output.joblib')
            self.model = joblib.load(model_path)
            rospy.loginfo("Modelo MLP (duas saídas) carregado com sucesso.")
        except FileNotFoundError:
            rospy.logerr("Arquivo do modelo 'mlp_line_follower_dual_output.joblib' não encontrado. Verifique o caminho.")
            rospy.signal_shutdown("Modelo não encontrado.")
            return

        # --- Parâmetros do robô ---
        self.max_linear_speed = 0.62
        self.min_linear_speed = 0.1
        self.max_angular_speed = 4.0

        # --- Mapeamento de pesos dos sensores ---
        self.sensor_weights = [
             0,    # centro
            -1, -2, -3, -4, -5, -6,   # esquerda
             1,  2,  3,  4,  5,  6    # direita
        ]

        # --- Variáveis internas ---
        self.last_sensor_values = [0] * len(self.sensor_weights)
        self.current_error = 0.0
        self.last_angular_z_command = 0.0
        self.last_linear_x_command = 0.0
        self.is_running = False

        # --- Coleta de dados e RMSE ---
        self.data_logging = []
        self.rmse_pub = rospy.Publisher('/line_follower/rmse_nn', Float64, queue_size=1)

        # --- Publicadores e subscritores ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)

        # --- Interface de controle por teclado ---
        rospy.loginfo("Nó de controle com rede neural (duas saídas) iniciado.")
        rospy.loginfo("Pressione 's' para Ligar/Desligar o robô e 'q' para encerrar.")
        self.settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        rospy.Timer(rospy.Duration(0.1), self.key_check_callback)
        rospy.on_shutdown(self.shutdown_hook)

    # ---------- TECLADO ----------
    def key_check_callback(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            self.key_handler(key)

    def key_handler(self, key):
        if key == 's':
            self.is_running = not self.is_running
            if self.is_running:
                rospy.loginfo("Controle Neural ATIVADO.")
                self.data_logging = []
            else:
                rospy.loginfo("Controle Neural DESATIVADO. Salvando dados...")
                self.save_data_to_file()
        elif key == 'q':
            rospy.loginfo("Encerrando nó por comando do usuário.")
            rospy.signal_shutdown("Encerrado pelo usuário.")
        else:
            rospy.loginfo("Comandos disponíveis: 's' para ligar/desligar | 'q' para sair.")

    # ---------- SENSOR ----------
    def sensor_callback(self, msg):
        self.last_sensor_values = list(msg.data)
        
        # Calcular erro com base nos sensores ativos
        weighted_sum = 0.0
        active = 0
        for i, val in enumerate(self.last_sensor_values):
            if val == 1:
                weighted_sum += self.sensor_weights[i]
                active += 1

        twist = Twist()

        if active > 0:
            self.current_error = weighted_sum / active
        else:
            # Nenhum sensor ativo → manter erro anterior
            self.current_error = self.current_error

        if self.is_running:
            if active > 0:
                # --- Predição normal ---
                input_data = np.array([self.last_sensor_values + [self.current_error]])
                predicted = self.model.predict(input_data)[0]  # [angular_z, linear_x]

                predicted_angular = np.clip(predicted[0], -self.max_angular_speed, self.max_angular_speed)
                predicted_linear = np.clip(predicted[1], self.min_linear_speed, self.max_linear_speed)

                self.last_angular_z_command = predicted_angular
                self.last_linear_x_command = predicted_linear

                twist.angular.z = predicted_angular
                twist.linear.x = predicted_linear

                rospy.loginfo(f"NN ATIVA | Erro: {self.current_error:.2f} | "
                              f"Angular Z: {predicted_angular:.2f} | Linear X: {predicted_linear:.2f}")

            else:
                # --- Nenhum sensor ativo: mantém última angular ---
                twist.angular.z = self.last_angular_z_command
                twist.linear.x = self.min_linear_speed

                rospy.logwarn("Linha NÃO DETECTADA — mantendo última virada.")

            # --- Armazena dados de execução ---
            self.data_logging.append([
                rospy.get_time(),
                *self.last_sensor_values,
                self.current_error,
                twist.angular.z,
                twist.linear.x
            ])

        else:
            # Controle desativado → parar o robô
            twist.angular.z = 0.0
            twist.linear.x = 0.0
            self.last_angular_z_command = 0.0
            self.last_linear_x_command = 0.0
            rospy.loginfo_throttle(2, "NN INATIVA | Robô parado.")

        self.cmd_vel_pub.publish(twist)

    # ---------- SALVAR DADOS ----------
    def save_data_to_file(self):
        if not self.data_logging:
            rospy.logwarn("Nenhum dado coletado para salvar.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"line_follower_data_nn_dual_{timestamp}.csv"

        header = [
            "timestamp",
            *[f"sensor_{i}" for i in range(len(self.last_sensor_values))],
            "error",
            "angular_z_output",
            "linear_x_output"
        ]

        try:
            with open(filename, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(header)
                writer.writerows(self.data_logging)

            rospy.loginfo(f"Dados salvos em '{filename}'")

            # Cálculo simples de RMSE baseado no erro
            mse = np.mean([entry[len(self.last_sensor_values) + 1]**2 for entry in self.data_logging])
            rmse = math.sqrt(mse)
            rospy.loginfo(f"RMSE calculado: {rmse:.4f}")

            msg = Float64()
            msg.data = rmse
            self.rmse_pub.publish(msg)

        except Exception as e:
            rospy.logerr(f"Erro ao salvar dados: {e}")

    # ---------- FINALIZAÇÃO ----------
    def shutdown_hook(self):
        self.is_running = False
        if self.data_logging:
            self.save_data_to_file()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Nó encerrado e configurações do terminal restauradas.")

if __name__ == '__main__':
    try:
        controller = LineFollowerNNDual()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
