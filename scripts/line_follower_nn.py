#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray
import joblib
import os
import numpy as np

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
            else:
                rospy.loginfo("Controle da Rede Neural DESATIVADO. Robô PARADO.")
                self.last_angular_z_command = 0.0 # Zera o comando ao parar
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
            current_error = total_weighted_sum / active_sensors_count
        else:
            current_error = 0.0
        
        input_data = np.array([self.last_sensor_values + [current_error]])

        twist_cmd = Twist()
        
        if self.is_running:
            if active_sensors_count > 0:
                predicted_angular_z = self.model.predict(input_data)[0]
                angular_z_output = max(min(predicted_angular_z, self.max_angular_speed), -self.max_angular_speed)
                self.last_angular_z_command = angular_z_output
                rospy.loginfo(f"NN ATIVA | Erro: {current_error:.2f} | Angular Z (Previsto): {angular_z_output:.2f}")

            else:
                angular_z_output = self.last_angular_z_command
                rospy.logwarn("Linha NÃO DETECTADA. Mantendo última virada.")
            
            twist_cmd.linear.x = self.linear_speed
            twist_cmd.angular.z = angular_z_output
        else:
            twist_cmd.linear.x = 0.0
            twist_cmd.angular.z = 0.0
            self.last_angular_z_command = 0.0

        self.cmd_vel_pub.publish(twist_cmd)

    def shutdown_hook(self):
        self.is_running = False
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Nó do controlador de rede neural encerrado. Configurações do terminal restauradas.")

if __name__ == '__main__':
    try:
        controller = LineFollowerNN()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass