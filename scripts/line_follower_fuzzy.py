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
Controle do Robô (Fuzzy):
's': Ligar/Desligar o controlador Fuzzy
'q': Sair do nó (salva dados e encerra)

Robô PARADO quando o controle Fuzzy está desligado.
"""

class LineFollowerFuzzy:
    def __init__(self):
        rospy.init_node('line_follower_fuzzy', anonymous=True)

        # --- Parâmetros do Robô ---
        self.linear_speed = 0.5  # Velocidade linear base do robô (m/s)
        self.wheel_radius = 0.028
        self.wheel_separation = 0.128

        # --- Parâmetros de Escala ---
        self.Kp_fuzzy_scale = 1.0 
        self.Kd_fuzzy_scale = 0.5 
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
        
        # --- Variáveis do Controle Fuzzy ---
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
        # Universo do Erro expandido para [-50.0, 50.0]
        error_universe_range = [-50.0, 50.0] 
        error = ctrl.Antecedent(np.arange(error_universe_range[0], error_universe_range[1] + 1e-9, 0.1), 'error')
        
        # Delta Erro: Faixa mantida, universo ligeiramente expandido
        delta_error_universe_range = [-3.0, 3.0] 
        delta_error = ctrl.Antecedent(np.arange(delta_error_universe_range[0], delta_error_universe_range[1] + 1e-9, 0.1), 'delta_error')

        # --- Variáveis de Saída Fuzzy ---
        # Velocidade Angular: Universo de -4 a 4 rad/s
        angular_velocity_universe_range = [-4.0, 4.0]
        angular_velocity = ctrl.Consequent(np.arange(angular_velocity_universe_range[0], angular_velocity_universe_range[1] + 1e-9, 0.01), 'angular_velocity')


        # --- Funções de Pertinência para o Erro (Ainda MAIS RESPONSIVAS) ---
        # Pontos ajustados para ativar termos mais fortes com desvios menores.
        # As sobreposições são maiores e as inclinações mais íngremes.
        
        # Erro Negativo Extremo (NG): Cobrir valores muito negativos
        # Ativa forte correção a partir de -5, satura rápido
        error['NG'] = fuzz.trapmf(error.universe, [-50.0, -40.0, -8.0, -4.0]) 
        # Erro Negativo (N): Valores negativos significativos
        # Transição mais acentuada de -8 a -0.5
        error['N'] = fuzz.trimf(error.universe, [-8.0, -4.0, -0.5]) 
        # Erro Negativo Pequeno (NP): Valores ligeiramente negativos
        # Muito influente e próximo ao centro, ativa a partir de -1.0
        error['NP'] = fuzz.trimf(error.universe, [-1.0, -0.3, 0.0]) 
        # Erro Zero (Z): Região central, EXTREMAMENTE estreita
        error['Z'] = fuzz.trimf(error.universe, [-0.1, 0.0, 0.1]) # Quase apenas o zero exato
        # Erro Positivo Pequeno (PP): Valores ligeiramente positivos
        # Muito influente e próximo ao centro, ativa a partir de 1.0
        error['PP'] = fuzz.trimf(error.universe, [0.0, 0.3, 1.0]) 
        # Erro Positivo (P): Valores positivos significativos
        # Transição mais acentuada de 0.5 a 8.0
        error['P'] = fuzz.trimf(error.universe, [0.5, 4.0, 8.0]) 
        # Erro Positivo Extremo (PG): Cobrir valores muito positivos
        # Ativa forte correção a partir de 4.0, satura rápido
        error['PG'] = fuzz.trapmf(error.universe, [4.0, 8.0, 40.0, 50.0]) 


        # --- Funções de Pertinência para o Delta Erro (Mantidas, já são bem agressivas) ---
        # 'Zero' muito estreito, 'Neg' e 'Pos' ativam rápido.
        delta_error['Neg'] = fuzz.trimf(delta_error.universe, [-3.0, -0.2, 0.0]) 
        delta_error['Zero'] = fuzz.trimf(delta_error.universe, [-0.1, 0.0, 0.1]) 
        delta_error['Pos'] = fuzz.trimf(delta_error.universe, [0.0, 0.2, 3.0])   

        # --- Funções de Pertinência para a Velocidade Angular (Saída - AINDA MAIS AGRESSIVAS) ---
        # Aumentadas para serem ainda mais próximas dos limites -4.0 e 4.0,
        # e as faixas "Fraco" e "Médio" também são mais fortes, forçando mais a virada.
        angular_velocity['VD_Forte'] = fuzz.trimf(angular_velocity.universe, [-4.0, -4.0, -3.0]) # Atinge -4.0 mais cedo
        angular_velocity['VD_Medio'] = fuzz.trimf(angular_velocity.universe, [-3.5, -2.5, -1.5]) # Valores mais fortes
        angular_velocity['VD_Fraco'] = fuzz.trimf(angular_velocity.universe, [-2.0, -1.0, 0.0]) # Valores mais fortes
        angular_velocity['Reto'] = fuzz.trimf(angular_velocity.universe, [-0.3, 0.0, 0.3])         
        angular_velocity['VE_Fraco'] = fuzz.trimf(angular_velocity.universe, [0.0, 1.0, 2.0])     # Valores mais fortes
        angular_velocity['VE_Medio'] = fuzz.trimf(angular_velocity.universe, [1.5, 2.5, 3.5])     # Valores mais fortes
        angular_velocity['VE_Forte'] = fuzz.trimf(angular_velocity.universe, [3.0, 4.0, 4.0])     # Atinge 4.0 mais cedo

        # --- Regras Fuzzy (Ajustadas para aumentar a agressividade baseada no erro e delta_error) ---
        # As regras agora irão gerar saídas mais fortes para desvios menores e mudanças mais rápidas.
        # Damos mais peso ao delta_error para "puxar" o robô de volta.
        
        # Regras para Erro Negativo Extremo (NG): Robô muito à direita, virar MUITO para a ESQUERDA
        rule1 = ctrl.Rule(error['NG'] & delta_error['Neg'], angular_velocity['VE_Forte']) # NG e Neg: Vira o MÁXIMO
        rule2 = ctrl.Rule(error['NG'] & delta_error['Zero'], angular_velocity['VE_Forte']) # NG e Zero: Vira o MÁXIMO
        rule3 = ctrl.Rule(error['NG'] & delta_error['Pos'], angular_velocity['VE_Forte']) # NG e Pos: Vira o MÁXIMO (mesmo se estiver voltando, é erro grande!)

        # Regras para Erro Negativo (N): Robô à direita, virar para a ESQUERDA
        rule4 = ctrl.Rule(error['N'] & delta_error['Neg'], angular_velocity['VE_Forte']) # N e Neg: Vira FORTE
        rule5 = ctrl.Rule(error['N'] & delta_error['Zero'], angular_velocity['VE_Medio']) # N e Zero: Vira MÉDIO
        rule6 = ctrl.Rule(error['N'] & delta_error['Pos'], angular_velocity['VE_Fraco']) # N e Pos: Vira FRACO (já está voltando)

        # Regras para Erro Negativo Pequeno (NP): Robô ligeiramente à direita, virar levemente para a ESQUERDA
        rule7 = ctrl.Rule(error['NP'] & delta_error['Neg'], angular_velocity['VE_Medio']) # NP e Neg: Vira MÉDIO (puxa mais forte)
        rule8 = ctrl.Rule(error['NP'] & delta_error['Zero'], angular_velocity['VE_Fraco']) # NP e Zero: Vira FRACO
        rule9 = ctrl.Rule(error['NP'] & delta_error['Pos'], angular_velocity['Reto']) # NP e Pos: Reduz para RETO

        # Regras para Erro Zero (Z): Robô no centro, vai RETO
        rule10 = ctrl.Rule(error['Z'] & delta_error['Neg'], angular_velocity['VE_Fraco']) # Z e Neg: Virar FRACO (inicia correção)
        rule11 = ctrl.Rule(error['Z'] & delta_error['Zero'], angular_velocity['Reto']) # Z e Zero: RETO
        rule12 = ctrl.Rule(error['Z'] & delta_error['Pos'], angular_velocity['VD_Fraco']) # Z e Pos: Virar FRACO (inicia correção)

        # Regras para Erro Positivo Pequeno (PP): Robô ligeiramente à esquerda, virar levemente para a DIREITA
        rule13 = ctrl.Rule(error['PP'] & delta_error['Neg'], angular_velocity['Reto']) # PP e Neg: Reduz para RETO
        rule14 = ctrl.Rule(error['PP'] & delta_error['Zero'], angular_velocity['VD_Fraco']) # PP e Zero: Vira FRACO
        rule15 = ctrl.Rule(error['PP'] & delta_error['Pos'], angular_velocity['VD_Medio']) # PP e Pos: Vira MÉDIO (puxa mais forte)

        # Regras para Erro Positivo (P): Robô à esquerda, virar para a DIREITA
        rule16 = ctrl.Rule(error['P'] & delta_error['Neg'], angular_velocity['VD_Fraco']) # P e Neg: Vira FRACO
        rule17 = ctrl.Rule(error['P'] & delta_error['Zero'], angular_velocity['VD_Medio']) # P e Zero: Vira MÉDIO
        rule18 = ctrl.Rule(error['P'] & delta_error['Pos'], angular_velocity['VD_Forte']) # P e Pos: Vira FORTE

        # Regras para Erro Positivo Grande (PG): Robô muito à esquerda, virar MUITO para a DIREITA
        rule19 = ctrl.Rule(error['PG'] & delta_error['Neg'], angular_velocity['VD_Forte']) # PG e Neg: Vira o MÁXIMO
        rule20 = ctrl.Rule(error['PG'] & delta_error['Zero'], angular_velocity['VD_Forte']) # PG e Zero: Vira o MÁXIMO
        rule21 = ctrl.Rule(error['PG'] & delta_error['Pos'], angular_velocity['VD_Forte']) # PG e Pos: Vira o MÁXIMO


        # Criar o sistema de controle Fuzzy
        self.fuzzy_control = ctrl.ControlSystem([
            rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9,
            rule10, rule11, rule12, rule13, rule14, rule15, rule16, rule17,
            rule18, rule19, rule20, rule21
        ])
        self.fuzzy_simulation = ctrl.ControlSystemSimulation(self.fuzzy_control)
        
        # Opcional: Visualizar funções de pertinência (descomente para debug)
        # error.view()
        # delta_error.view()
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
                self.last_error = self.current_error 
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
        
        current_error = 0.0
        active_sensors_count = 0
        
        for i in range(len(self.last_sensor_values)):
            if self.last_sensor_values[i] == 1:
                current_error += self.sensor_weights[i]
                active_sensors_count += 1
        
        self.current_error = current_error 

        twist_cmd = Twist()
        
        if self.pid_enabled:
            delta_error = current_error - self.last_error
            self.last_error = current_error 
            
            if active_sensors_count > 0:
                self.fuzzy_simulation.input['error'] = current_error
                self.fuzzy_simulation.input['delta_error'] = delta_error

                try:
                    self.fuzzy_simulation.compute()
                    angular_z_output_unscaled = self.fuzzy_simulation.output['angular_velocity']
                    
                    angular_z_output = angular_z_output_unscaled 
                    
                    angular_z_output = max(min(angular_z_output, self.max_angular_speed), -self.max_angular_speed)

                    self.last_angular_z_command = angular_z_output 
                    rospy.loginfo(f"Linha DETECTADA (Fuzzy). Erro: {self.current_error:.2f} | Delta Erro: {delta_error:.2f} | Angular Z: {angular_z_output:.2f}")

                except ValueError as e:
                    rospy.logwarn(f"Erro na computação Fuzzy (fora do universo ou regras não ativadas): {e}. Erro de entrada: {current_error:.2f}, Delta Erro: {delta_error:.2f}. Usando último comando.")
                    angular_z_output = self.last_angular_z_command 
                    
            else: # Linha perdida (active_sensors_count == 0)
                angular_z_output = self.last_angular_z_command 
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
        
        # --- Log para Depuração e Coleta de Dados ---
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