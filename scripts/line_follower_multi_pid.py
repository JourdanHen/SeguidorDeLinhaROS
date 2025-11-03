#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray, Float64
import math
import csv
import time
import sys
import select
import termios
import tty

msg_control = """
Controle do PID:
's': Ligar/Desligar o controlador PID
'q': Sair do nó (salva dados e encerra)

Robô PARADO quando o PID está desligado.
"""

class LineFollowerMultiPID:
    def __init__(self):
        rospy.init_node('line_follower_multi_pid', anonymous=True)

        # --- Velocidades ---
        self.linear_speed_max = 0.62   # velocidade linear máxima
        self.linear_speed_min = 0.1   # velocidade linear mínima
        self.linear_speed = 0.0       # saída linear atual

        # --- Parâmetros PID Angular ---
        self.Kp_ang = 1.5
        self.Ki_ang = 0.01
        self.Kd_ang = 0.6
        self.last_error_ang = 0.0
        self.integral_error_ang = 0.0
        self.max_angular_speed = 4.0

        # --- Parâmetro PID Linear (apenas proporcional simplificado) ---
        self.K_lin = 0.05  # quanto a velocidade linear reduz com |erro|

        # --- Variáveis auxiliares ---
        self.last_sensor_values = [0] * 13
        self.current_error = 0.0
        self.last_angular_z_command = 0.0
        self.linear_x_output = 0.0
        self.data_logging = []
        self.pid_enabled = False

        # --- Mapeamento dos sensores ---
        self.sensor_weights = [
             0, -1, -2, -3, -4, -5, -6,  # esquerda
             1,  2,  3,  4,  5,  6       # direita
        ]

        # --- ROS Pubs/Subs ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.sensor_sub = rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)
        self.rmse_pub = rospy.Publisher('/line_follower/rmse', Float64, queue_size=1)

        # --- Configuração teclado ---
        self.settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        rospy.Timer(rospy.Duration(0.1), self.key_check_callback)
        rospy.on_shutdown(self.shutdown_hook)

        rospy.loginfo("Nó do controlador PID (Angular + Linear) iniciado.")
        rospy.loginfo(msg_control)

    # ===============================================================
    # TECLADO
    # ===============================================================
    def key_check_callback(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            self.key_handler(key)

    def key_handler(self, key):
        if key == 's':
            self.pid_enabled = not self.pid_enabled
            if self.pid_enabled:
                rospy.loginfo("Controle PID ATIVADO.")
                self.reset_pid()
                self.data_logging = []
            else:
                rospy.loginfo("Controle PID DESATIVADO. Salvando dados...")
                self.save_data_to_file()
        elif key == 'q':
            rospy.loginfo("Saindo...")
            rospy.signal_shutdown("Usuário solicitou encerramento.")

    # ===============================================================
    # CALLBACK DOS SENSORES
    # ===============================================================
    def sensor_callback(self, msg):
        self.last_sensor_values = msg.data
        total_weighted_sum = 0.0
        active_sensors_count = 0

        for i, val in enumerate(self.last_sensor_values):
            if val == 1:
                total_weighted_sum += self.sensor_weights[i]
                active_sensors_count += 1

        if active_sensors_count > 0:
            current_error = total_weighted_sum / active_sensors_count
        else:
            current_error = 0.0

        self.current_error = current_error
        twist_cmd = Twist()

        if self.pid_enabled:
            if active_sensors_count > 0:
                # --- PID Angular ---
                proportional = self.Kp_ang * current_error
                self.integral_error_ang += current_error
                self.integral_error_ang = max(min(self.integral_error_ang, 50), -50)
                integral = self.Ki_ang * self.integral_error_ang
                derivative = self.Kd_ang * (current_error - self.last_error_ang)
                self.last_error_ang = current_error

                angular_z_output = -(proportional + integral + derivative)
                angular_z_output = max(min(angular_z_output, self.max_angular_speed), -self.max_angular_speed)
                self.last_angular_z_command = angular_z_output

                # --- PID Linear (dependente do erro) ---
                v = self.linear_speed_max - self.K_lin * abs(current_error)
                self.linear_speed = max(self.linear_speed_min, min(self.linear_speed_max, v))

                rospy.loginfo(f"Erro={self.current_error:.2f} | v={self.linear_speed:.2f} | w={angular_z_output:.2f}")
            else:
                # Linha perdida → reduz velocidade e mantém última curva
                angular_z_output = self.last_angular_z_command
                self.linear_speed = self.linear_speed_min
                rospy.logwarn("Linha perdida. Mantendo última direção e reduzindo velocidade.")

            twist_cmd.linear.x = self.linear_speed
            twist_cmd.angular.z = angular_z_output

        else:
            twist_cmd.linear.x = 0.0
            twist_cmd.angular.z = 0.0
            self.reset_pid()

        self.linear_x_output = twist_cmd.linear.x
        self.last_angular_z = twist_cmd.angular.z
        self.cmd_vel_pub.publish(twist_cmd)

        # Log
        if self.pid_enabled:
            self.data_logging.append([
                rospy.get_time(),
                *self.last_sensor_values,
                self.current_error,
                self.last_angular_z,
                self.linear_x_output
            ])

    # ===============================================================
    # RESET & LOG
    # ===============================================================
    def reset_pid(self):
        self.last_error_ang = 0.0
        self.integral_error_ang = 0.0
        self.last_angular_z_command = 0.0

    def save_data_to_file(self):
        if not self.data_logging:
            rospy.logwarn("Nenhum dado coletado.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"line_follower_multi_pid_{timestamp}.csv"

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

            rospy.loginfo(f"Dados salvos em {filename}")

            # Calcular RMSE do erro
            sum_sq_err = sum([(entry[len(self.last_sensor_values) + 1])**2 for entry in self.data_logging])
            n = len(self.data_logging)
            if n > 0:
                rmse = math.sqrt(sum_sq_err / n)
                self.rmse_pub.publish(Float64(rmse))
                rospy.loginfo(f"RMSE = {rmse:.4f}")

        except Exception as e:
            rospy.logerr(f"Erro ao salvar dados: {e}")

    def shutdown_hook(self):
        rospy.loginfo("Encerrando nó...")
        if self.pid_enabled or self.data_logging:
            self.save_data_to_file()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Configurações do terminal restauradas.")

# ===============================================================
# MAIN
# ===============================================================
if __name__ == '__main__':
    try:
        controller = LineFollowerMultiPID()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
