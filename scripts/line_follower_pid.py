#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray, Float64
import math
import csv
import time # Para gerar timestamp no nome do arquivo

# --- Para captura de tecla sem bloqueio ---
import sys
import select
import termios
import tty
# --- Fim da importação de captura de tecla ---

# Mensagens de controle de teclado
msg_control = """
Controle do PID:
's': Ligar/Desligar o controlador PID
'q': Sair do nó (salva dados e encerra)

Robô PARADO quando o PID está desligado.
"""

class LineFollowerPID:
    def __init__(self):
        rospy.init_node('line_follower_pid', anonymous=True)

        # --- Parâmetros do Robô ---
        self.linear_speed = 0.5  # Velocidade linear base do robô (m/s)
        self.linear_speed_max = 0.5
        self.linear_speed_min = 0.1   # velocidade linear mínima
        self.wheel_radius = 0.028
        self.wheel_separation = 0.128

        # --- Ganhos PID ---
        self.Kp = 1.5
        self.Ki = 0.01
        self.Kd = 0.6

        # --- Variáveis do PID ---
        self.last_error = 0.0
        self.integral_error = 0.0
        self.max_angular_speed = 4

        # --- Variáveis para cálculo do RMSE ---
        self.sum_squared_error = 0.0
        self.error_sample_count = 0
        self.rmse_pub = rospy.Publisher('/line_follower/rmse', Float64, queue_size=1) # Publicador para o RMSE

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
        
        # --- Publicadores e Subscritores ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.sensor_sub = rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)
        
        # --- Controle de estado do PID e coleta de dados ---
        self.pid_enabled = False # O PID começa desativado
        self.data_logging = [] # Lista para armazenar os dados para o arquivo
        self.last_sensor_values = [0] * len(self.sensor_weights) # Para guardar a última leitura
        self.last_angular_z_command = 0.0 # Guarda o último comando angular válido
        self.current_error = 0.0 # Guardar o erro atual para o log
        self.linear_x_output = 0.0 # Guardar a saída linear atual

        rospy.loginfo("Nó do controlador PID de seguidor de linha iniciado.")
        rospy.loginfo(msg_control)

        # --- Configuração para leitura de tecla ---
        self.settings = termios.tcgetattr(sys.stdin) # Salva as configurações originais do terminal
        tty.setcbreak(sys.stdin.fileno()) # Muda para o modo "cbreak" (não espera Enter)

        # Iniciar um timer para leitura de teclado em segundo plano
        rospy.Timer(rospy.Duration(0.1), self.key_check_callback)

        # Registrar um callback para quando o nó for desligado
        rospy.on_shutdown(self.shutdown_hook)

    def key_check_callback(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            self.key_handler(key)

    def key_handler(self, key):
        if key == 's':
            self.pid_enabled = not self.pid_enabled
            if self.pid_enabled:
                rospy.loginfo("Controle PID ATIVADO.")
                # Resetar variáveis PID ao ativar para uma nova "corrida"
                self.last_error = 0.0
                self.integral_error = 0.0
                self.data_logging = [] # Limpa dados anteriores para nova coleta
                rospy.loginfo("Coleta de dados para RMSE iniciada.")
            else:
                rospy.loginfo("Controle PID DESATIVADO. Robô PARADO.")
                self.save_data_to_file() # Salva os dados quando desativado
                rospy.loginfo("Coleta de dados para RMSE finalizada e salva.")
        elif key == 'q':
            rospy.loginfo("Tecla 'q' pressionada. Encerrando nó.")
            rospy.signal_shutdown("Usuário solicitou encerramento.")
        else:
            rospy.loginfo(f"Tecla '{key}' pressionada. Comandos: 's' para toggle PID, 'q' para sair.")


    def sensor_callback(self, msg):
        self.last_sensor_values = msg.data
        
        # --- NOVO CÁLCULO DO ERRO: MÉDIA DOS PESOS ---
        total_weighted_sum = 0.0
        active_sensors_count = 0
        
        for i in range(len(self.last_sensor_values)):
            if self.last_sensor_values[i] == 1:  # Se o sensor detectar a linha branca
                total_weighted_sum += self.sensor_weights[i]
                active_sensors_count += 1
        
        # Calcula a média se houver sensores ativos.
        # Se active_sensors_count for 0, current_error permanece 0.0.
        if active_sensors_count > 0:
            current_error = total_weighted_sum / active_sensors_count
        else:
            current_error = 0.0 # Se nenhum sensor ativo, erro é 0 (será tratado pela lógica de "linha perdida")
            
        self.current_error = current_error # Guarda o erro calculado para o log

        twist_cmd = Twist()
        
        if self.pid_enabled:
            # Se a linha for detectada, calcula o PID normalmente
            if active_sensors_count > 0: # Garante que há pelo menos um sensor na linha para computar PID
                proportional = self.Kp * current_error
                
                self.integral_error += current_error
                if self.integral_error > 50: self.integral_error = 50
                if self.integral_error < -50: self.integral_error = -50
                integral = self.Ki * self.integral_error

                derivative = self.Kd * (current_error - self.last_error)
                self.last_error = current_error

                # Calcula a nova velocidade angular e a guarda
                angular_z_output = -(proportional + integral + derivative) 
                angular_z_output = max(min(angular_z_output, self.max_angular_speed), -self.max_angular_speed)
                self.last_angular_z_command = angular_z_output # Atualiza o último comando válido
                self.linear_speed = self.linear_speed_max

                rospy.loginfo(f"Linha DETECTADA. Erro: {self.current_error:.2f}")

            # Se a linha for perdida (active_sensors_count == 0)
            else:
                # Mantém a última velocidade angular conhecida
                angular_z_output = self.last_angular_z_command 
                # Opcional: Reduzir a velocidade linear ao perder a linha
                self.linear_speed = self.linear_speed_min
                rospy.logwarn("Linha NÃO DETECTADA. Mantendo última virada.")
            
            twist_cmd.linear.x = self.linear_speed
            twist_cmd.angular.z = angular_z_output
        else:
            # PID desativado, robô para completamente
            twist_cmd.linear.x = 0.0
            twist_cmd.angular.z = 0.0
            # Resetar variáveis PID quando desativado
            self.last_error = 0.0 
            self.integral_error = 0.0
            # Garante que o log mostre 0.0 para angular_z quando desligado
            angular_z_output = 0.0 
            self.last_angular_z_command = 0.0 # Zera também o último comando conhecido ao parar

        self.linear_x_output = twist_cmd.linear.x
        self.last_angular_z = twist_cmd.angular.z # Usa o comando final que será publicado para o log

        self.cmd_vel_pub.publish(twist_cmd)
        
        # --- Log para Depuração e Coleta de Dados ---
        if self.pid_enabled:
            # Garante que o RMSE é calculado com base nos comandos que foram realmente enviados
            self.data_logging.append([
                rospy.get_time(),
                *self.last_sensor_values,
                self.current_error, 
                self.last_angular_z, 
                self.linear_x_output
            ])
            rospy.loginfo(f"PID ATIVO | Sensores: {self.last_sensor_values} | Erro: {self.current_error:.2f} | Angular Z: {self.last_angular_z:.2f}")
        else:
            rospy.loginfo(f"PID INATIVO | Sensores: {self.last_sensor_values} | Erro: {self.current_error:.2f} | Angular Z: {self.last_angular_z:.2f} (Robô PARADO)")


    def save_data_to_file(self):
        if not self.data_logging:
            rospy.logwarn("Nenhum dado coletado para salvar ou calcular RMSE.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"line_follower_data_{timestamp}.csv"
        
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
        rospy.loginfo("Nó PID de seguidor de linha encerrando.")
        if self.pid_enabled or self.data_logging:
             self.save_data_to_file()
        
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Configurações do terminal restauradas.")
        
if __name__ == '__main__':
    try:
        controller = LineFollowerPID()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass