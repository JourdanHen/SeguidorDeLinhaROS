#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray, Float64
import math
import csv
import time

# --- Para captura de tecla sem bloqueio ---
import sys
import select
import termios
import tty
# --- Fim da importação de captura de tecla ---

# --- Importações para Lógica Fuzzy ---
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
# --- Fim das importações Fuzzy ---

# Mensagens de controle de teclado
msg_control = """
Controle do Robô (Fuzzy - Erro Modificado):
's': Ligar/Desligar o controlador Fuzzy
'q': Sair do nó (salva dados e encerra)

Robô PARADO quando o controle Fuzzy está desligado.
"""

class LineFollowerFuzzy:
    def __init__(self):
        rospy.init_node('line_follower_fuzzy', anonymous=True)

        # --- Parâmetros do Robô ---
        self.linear_speed = 0.5  # Velocidade linear base do robô (m/s)
        self.linear_speed_max = 0.5
        self.linear_speed_min = 0.1   # velocidade linear mínima


        # --- Parâmetros de Escala ---
        self.max_angular_speed = 4.0 # Limite da velocidade angular de saída: -4 a 4 rad/s

        # --- Variáveis para cálculo do RMSE ---
        self.sum_squared_error = 0.0
        self.error_sample_count = 0
        self.rmse_pub = rospy.Publisher('/line_follower/rmse', Float64, queue_size=1)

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
        
        # --- Variáveis de Controle ---
        self.last_error = 0.0 
        self.current_error = 0.0
        self.last_angular_z_command = 0.0 
        self.linear_x_output = 0.0
        self.last_sensor_values = [0] * len(self.sensor_weights)

        # --- Configuração do Sistema Fuzzy ---
        self.setup_fuzzy_controller()
        
        # --- Publicadores e Subscritores ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.sensor_sub = rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)
        
        # --- Controle de estado e coleta de dados ---
        self.pid_enabled = False 
        self.data_logging = []

        rospy.loginfo("Nó do controlador Fuzzy de seguidor de linha iniciado.")
        rospy.loginfo(msg_control)

        # --- Configuração para leitura de tecla ---
        self.settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        rospy.Timer(rospy.Duration(0.1), self.key_check_callback)
        rospy.on_shutdown(self.shutdown_hook)

    def setup_fuzzy_controller(self):
        # --- Variáveis de Entrada Fuzzy ---
        # NOVO: Universo do Erro expandido para a nova lógica
        # O erro pode ir de +/- (6 + 5 + ... + 1) / (6 - 1) = +/- 21/5 = +/- 4.2
        # Então, uma faixa de [-5.0, 5.0] é segura.
        error_universe_range = [-5.0, 5.0] 
        error = ctrl.Antecedent(np.arange(error_universe_range[0], error_universe_range[1] + 1e-9, 0.1), 'error')
        
        # --- Variáveis de Saída Fuzzy ---
        # NOVO: Universo da Velocidade Angular expandido para [-4.0, 4.0] rad/s
        angular_velocity_universe_range = [-4.5, 4.5]
        angular_velocity = ctrl.Consequent(np.arange(angular_velocity_universe_range[0], angular_velocity_universe_range[1] + 1e-9, 0.01), 'angular_velocity')

        # --- Funções de Pertinência para o Erro (Ajustadas para a nova lógica) ---
        # Mapeando os pontos de erro da sua tabela para os termos fuzzy
        error['E_ExtremoNeg'] = fuzz.trapmf(error.universe, [-45.0, -40.0, -3.5, -3.0]) # Erro <= -3.5 (satura em -4)
        error['E_AltoNeg'] = fuzz.trimf(error.universe, [-3.5, -3.0, -2.5]) # Erro = -3.2 a -3.0
        error['E_MedioNeg'] = fuzz.trimf(error.universe, [-3.0, -2.5, -1.5]) # Erro entre -3 e -2
        error['E_BaixoNeg'] = fuzz.trimf(error.universe, [-2.0, -1.5, -0.5]) # Erro entre -2 e -1
        error['E_PequenoNeg'] = fuzz.trimf(error.universe, [-1.5, -1.0, -0.1]) # Erro = -1
        error['E_Zero'] = fuzz.trimf(error.universe, [-0.5, 0.0, 0.5]) # Erro = 0
        error['E_PequenoPos'] = fuzz.trimf(error.universe, [0.1, 1.0, 1.5]) # Erro = 1
        error['E_BaixoPos'] = fuzz.trimf(error.universe, [0.5, 1.5, 2.0]) # Erro entre 1 e 2
        error['E_MedioPos'] = fuzz.trimf(error.universe, [1.5, 2.5, 3.0]) # Erro entre 2 e 3
        error['E_AltoPos'] = fuzz.trimf(error.universe, [2.5, 3.2, 3.5]) # Erro = 3
        error['E_ExtremoPos'] = fuzz.trapmf(error.universe, [3.0, 3.5, 40.0, 45.0]) # Erro >= 3.5 (satura em 4)


        # --- Funções de Pertinência para a Velocidade Angular (Saída) ---
        # Mapeando diretamente para os valores da sua tabela.
        # Nomes foram ajustados para refletir os valores
        angular_velocity['VE_Forte_Max'] = fuzz.trimf(angular_velocity.universe, [3.5, 4.0, 4.5])
        angular_velocity['VE_Forte'] = fuzz.trimf(angular_velocity.universe, [2.5, 3.2, 3.5])
        angular_velocity['VE_Medio'] = fuzz.trimf(angular_velocity.universe, [1, 2.5, 3.0])
        angular_velocity['VE_Fraco'] = fuzz.trimf(angular_velocity.universe, [0.5, 1.0, 2])
        angular_velocity['VE_Min'] = fuzz.trimf(angular_velocity.universe, [0.1, 0.5, 1.0])
        angular_velocity['Reto'] = fuzz.trimf(angular_velocity.universe, [-0.2, 0.0, 0.2])
        angular_velocity['VD_Min'] = fuzz.trimf(angular_velocity.universe, [-1.0, -0.5, -0.1])
        angular_velocity['VD_Fraco'] = fuzz.trimf(angular_velocity.universe, [-2, -1.0, -0.5])
        angular_velocity['VD_Medio'] = fuzz.trimf(angular_velocity.universe, [-3.0, -2.5, -1])
        angular_velocity['VD_Forte'] = fuzz.trimf(angular_velocity.universe, [-3.5, -3.2, -2.5])
        angular_velocity['VD_Forte_Max'] = fuzz.trimf(angular_velocity.universe, [-4.5, -4.0, -3.5])

        # --- Regras Fuzzy (Baseadas diretamente no Erro) ---
        # Mapeia cada termo do erro para uma saída angular correspondente.
        rule1 = ctrl.Rule(error['E_ExtremoNeg'], angular_velocity['VE_Forte_Max'])
        rule2 = ctrl.Rule(error['E_AltoNeg'], angular_velocity['VE_Forte'])
        rule3 = ctrl.Rule(error['E_MedioNeg'], angular_velocity['VE_Medio'])
        rule4 = ctrl.Rule(error['E_BaixoNeg'], angular_velocity['VE_Fraco'])
        rule5 = ctrl.Rule(error['E_PequenoNeg'], angular_velocity['VE_Min'])
        rule6 = ctrl.Rule(error['E_Zero'], angular_velocity['Reto'])
        rule7 = ctrl.Rule(error['E_PequenoPos'], angular_velocity['VD_Min'])
        rule8 = ctrl.Rule(error['E_BaixoPos'], angular_velocity['VD_Fraco'])
        rule9 = ctrl.Rule(error['E_MedioPos'], angular_velocity['VD_Medio'])
        rule10 = ctrl.Rule(error['E_AltoPos'], angular_velocity['VD_Forte'])
        rule11 = ctrl.Rule(error['E_ExtremoPos'], angular_velocity['VD_Forte_Max'])


        # Criar o sistema de controle Fuzzy
        self.fuzzy_control = ctrl.ControlSystem([
            rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9, rule10, rule11
        ])
        self.fuzzy_simulation = ctrl.ControlSystemSimulation(self.fuzzy_control)
        
        # Opcional: Visualizar funções de pertinência (descomente para debug)
        # error.view()
        # angular_velocity.view()
        # plt.show()


    def key_check_callback(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            self.key_handler(key)

    def key_handler(self, key):
        if key == 's':
            self.pid_enabled = not self.pid_enabled
            if self.pid_enabled:
                rospy.loginfo("Controle FUZZY ATIVADO.")
                self.last_error = 0.0 # Reiniciar para uma nova "corrida"
                self.data_logging = []
                rospy.loginfo("Coleta de dados para RMSE iniciada.")
            else:
                rospy.loginfo("Controle FUZZY DESATIVADO. Robô PARADO.")
                self.save_data_to_file()
                rospy.loginfo("Coleta de dados para RMSE finalizada e salva.")
        elif key == 'q':
            rospy.loginfo("Tecla 'q' pressionada. Encerrando nó.")
            rospy.signal_shutdown("Usuário solicitou encerramento.")
        else:
            rospy.loginfo(f"Tecla '{key}' pressionada. Comandos: 's' para toggle Fuzzy, 'q' para sair.")


    def sensor_callback(self, msg):
        self.last_sensor_values = msg.data
        
        total_weighted_sum = 0.0
        active_sensors_count = 0
        
        for i in range(len(self.last_sensor_values)):
            if self.last_sensor_values[i] == 1:
                total_weighted_sum += self.sensor_weights[i]
                active_sensors_count += 1
        
        # --- NOVO CÁLCULO DO ERRO: SOMA / (N-1) ---
        if active_sensors_count > 1:
            current_error = total_weighted_sum / (active_sensors_count - 1)
        elif active_sensors_count == 1:
            # Se apenas um sensor ativo, o erro é o próprio peso.
            current_error = total_weighted_sum
        else:
            current_error = 0.0
            
        self.current_error = current_error # Guarda o erro calculado para o log

        twist_cmd = Twist()
        
        if self.pid_enabled:
            # Não usamos delta_error neste modelo
            self.last_error = current_error # Atualiza last_error para a próxima iteração
            
            # --- Lógica Fuzzy ---
            if active_sensors_count > 0:
                self.fuzzy_simulation.input['error'] = current_error

                try:
                    self.fuzzy_simulation.compute()
                    angular_z_output = self.fuzzy_simulation.output['angular_velocity']
                    
                    angular_z_output = max(min(angular_z_output, self.max_angular_speed), -self.max_angular_speed)

                    self.last_angular_z_command = angular_z_output
                    self.linear_speed = self.linear_speed_max
                    rospy.loginfo(f"Linha DETECTADA (Fuzzy). Erro: {self.current_error:.2f} | Angular Z: {angular_z_output:.2f}")

                except ValueError as e:
                    rospy.logwarn(f"Erro na computação Fuzzy: {e}. Erro de entrada: {current_error:.2f}. Usando último comando.")
                    angular_z_output = self.last_angular_z_command
                    self.linear_speed = self.linear_speed_max
                    
            else: # Linha perdida
                angular_z_output = self.last_angular_z_command 
                self.linear_speed = self.linear_speed_min
                rospy.logwarn("Linha NÃO DETECTADA. Mantendo última virada.")
            
            twist_cmd.linear.x = self.linear_speed
            twist_cmd.angular.z = angular_z_output

        else:
            twist_cmd.linear.x = 0.0
            twist_cmd.angular.z = 0.0
            self.last_error = 0.0 
            self.last_angular_z_command = 0.0 
            angular_z_output = 0.0 

        self.linear_x_output = twist_cmd.linear.x
        self.last_angular_z = twist_cmd.angular.z

        self.cmd_vel_pub.publish(twist_cmd)
        
        # --- Log e Coleta de Dados ---
        if self.pid_enabled: 
            self.data_logging.append([
                rospy.get_time(),
                *self.last_sensor_values,
                self.current_error,
                self.last_angular_z,
                self.linear_x_output
            ])
            rospy.loginfo(f"FUZZY ATIVO | Sensores: {self.last_sensor_values} | Erro: {self.current_error:.2f} | Ang Z: {self.last_angular_z:.2f}")
        else:
            rospy.loginfo(f"FUZZY INATIVO | Sensores: {self.last_sensor_values} | Erro: {self.current_error:.2f} | Ang Z: {self.last_angular_z:.2f} (Robô PARADO)")


    def save_data_to_file(self):
        if not self.data_logging:
            rospy.logwarn("Nenhum dado coletado para salvar ou calcular RMSE.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"line_follower_data_fuzzy_{timestamp}.csv"
        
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
        rospy.loginfo("Nó do controlador Fuzzy encerrando.")
        if self.pid_enabled or self.data_logging:
             self.save_data_to_file()
        
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Configurações do terminal restauradas.")
        
if __name__ == '__main__':
    try:
        controller = LineFollowerFuzzy()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
