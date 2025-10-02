#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray, Float64
import joblib
import os
import numpy as np
import csv
import time

# --- Para captura de tecla sem bloqueio ---
import sys
import select
import termios
import tty
# --- Fim da importação de captura de tecla ---

class LineFollowerNN:
    def __init__(self):
        rospy.init_node('line_follower_nn', anonymous=True)

        # --- Carregar o modelo treinado ---
        try:
            model_path = os.path.join(os.path.dirname(__file__), 'mlp_line_follower.joblib')
            self.model = joblib.load(model_path)
            rospy.loginfo("Modelo da rede neural carregado com sucesso.")
        except FileNotFoundError:
            rospy.logerr("Arquivo do modelo 'mlp_line_follower.joblib' não encontrado. Verifique o caminho.")
            rospy.signal_shutdown("Modelo não encontrado.")
            return

        # --- Parâmetros do Robô ---
        self.linear_speed = 0.5
        self.linear_speed_max = 0.5
        self.linear_speed_min = 0.1   # velocidade linear mínima
        self.max_angular_speed = 4.0

        # --- Mapeamento de pesos dos sensores ---
        self.sensor_weights = [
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
        ]

        # --- Variáveis de estado ---
        self.last_angular_z_command = 0.0
        self.last_sensor_values = [0] * len(self.sensor_weights)
        self.is_running = False # Flag para controlar o estado do robô

        # --- Variáveis para coleta de dados e RMSE ---
        self.data_logging = []
        self.rmse_pub = rospy.Publisher('/line_follower/rmse_nn', Float64, queue_size=1)
        self.current_error = 0.0
        self.angular_z_output = 0.0
        self.linear_x_output = 0.0

        # --- Publicadores e Subscritores ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)

        rospy.loginfo("Nó do controlador de rede neural iniciado.")
        rospy.loginfo("Pressione 's' para Ligar/Desligar e 'q' para sair.")

        # --- Configuração para leitura de tecla ---
        self.settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        rospy.Timer(rospy.Duration(0.1), self.key_check_callback)
        rospy.on_shutdown(self.shutdown_hook)

    def key_check_callback(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            self.key_handler(key)

    def key_handler(self, key):
        if key == 's':
            self.is_running = not self.is_running
            if self.is_running:
                rospy.loginfo("Controle da Rede Neural ATIVADO.")
                self.data_logging = [] # Limpa dados anteriores para nova coleta
                rospy.loginfo("Coleta de dados para RMSE iniciada.")
            else:
                rospy.loginfo("Controle da Rede Neural DESATIVADO. Robô PARADO.")
                self.save_data_to_file() # Salva os dados quando desativado
                rospy.loginfo("Coleta de dados para RMSE finalizada e salva.")
        elif key == 'q':
            rospy.loginfo("Tecla 'q' pressionada. Encerrando nó.")
            rospy.signal_shutdown("Usuário solicitou encerramento.")
        else:
            rospy.loginfo(f"Comandos: 's' para toggle, 'q' para sair.")

    def sensor_callback(self, msg):
        self.last_sensor_values = list(msg.data)
        
        total_weighted_sum = 0.0
        active_sensors_count = 0
        for i in range(len(self.last_sensor_values)):
            if self.last_sensor_values[i] == 1:
                total_weighted_sum += self.sensor_weights[i]
                active_sensors_count += 1
        
        if active_sensors_count > 0:
            self.current_error = total_weighted_sum / active_sensors_count
        else:
            self.current_error = 0.0
        
        input_data = np.array([self.last_sensor_values + [self.current_error]])

        twist_cmd = Twist()
        
        if self.is_running:
            if active_sensors_count > 0:
                predicted_angular_z = self.model.predict(input_data)[0]
                self.angular_z_output = max(min(predicted_angular_z, self.max_angular_speed), -self.max_angular_speed)
                self.last_angular_z_command = self.angular_z_output
                self.linear_speed = self.linear_speed_max
                rospy.loginfo(f"NN ATIVA | Erro: {self.current_error:.2f} | Angular Z (Previsto): {self.angular_z_output:.2f}")

            else:
                self.angular_z_output = self.last_angular_z_command
                self.linear_speed = self.linear_speed_min
                rospy.logwarn("Linha NÃO DETECTADA. Mantendo última virada.")
            
            twist_cmd.linear.x = self.linear_speed
            twist_cmd.angular.z = self.angular_z_output
            self.linear_x_output = self.linear_speed

            # --- Coleta de dados quando o controle está ativo ---
            self.data_logging.append([
                rospy.get_time(),
                *self.last_sensor_values,
                self.current_error,
                self.angular_z_output,
                self.linear_x_output
            ])
            
        else:
            twist_cmd.linear.x = 0.0
            twist_cmd.angular.z = 0.0
            self.last_angular_z_command = 0.0
            self.angular_z_output = 0.0
            self.linear_x_output = 0.0
            rospy.loginfo(f"NN INATIVA | Erro: {self.current_error:.2f} | Angular Z: {self.angular_z_output:.2f} (Robô PARADO)")


        self.cmd_vel_pub.publish(twist_cmd)

    def save_data_to_file(self):
        if not self.data_logging:
            rospy.logwarn("Nenhum dado coletado para salvar ou calcular RMSE.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"line_follower_data_nn_{timestamp}.csv"
        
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
            rospy.loginfo(f"Dados salvos em: {filename}")

            sum_squared_error_for_rmse = sum([(entry[len(self.last_sensor_values) + 1])**2 for entry in self.data_logging])
            error_sample_count_for_rmse = len(self.data_logging)

            if error_sample_count_for_rmse > 0:
                mean_squared_error = sum_squared_error_for_rmse / error_sample_count_for_rmse
                rmse = math.sqrt(mean_squared_error)
                rospy.loginfo(f"RMSE calculado para os dados salvos: {rmse:.4f}")
                
                rmse_msg = Float64()
                rmse_msg.data = rmse
                self.rmse_pub.publish(rmse_msg)
            else:
                rospy.logwarn("Nenhum dado de erro coletado para calcular RMSE ao salvar.")

        except Exception as e:
            rospy.logerr(f"Erro ao salvar dados ou calcular RMSE: {e}")

    def shutdown_hook(self):
        self.is_running = False
        if self.data_logging:
            self.save_data_to_file()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Nó do controlador de rede neural encerrado. Configurações do terminal restauradas.")

if __name__ == '__main__':
    try:
        controller = LineFollowerNN()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass