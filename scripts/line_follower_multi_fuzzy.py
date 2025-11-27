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
Controle do Robô (Fuzzy Duplo - Angular e Linear Ajustavel):
's': Ligar/Desligar o controlador
'q': Sair do nó (salva dados e encerra)

Robô PARADO quando o controle está desligado.
"""

class LineFollowerDualFuzzy:
    def __init__(self):
        rospy.init_node('line_follower_dual_fuzzy', anonymous=True)

        # --- Parâmetros do Robô (Velocidade Linear) ---
        # Agora definimos explicitamente o Mínimo (0%) e o Máximo (100%)
        self.min_linear_speed_ms = 0.10  # Velocidade quando Fuzzy diz 0%
        self.max_linear_speed_ms = 0.62  # Velocidade quando Fuzzy diz 100%
        
        self.wheel_radius = 0.028
        self.wheel_separation = 0.128

        # --- Parâmetros de Escala Angular ---
        self.max_angular_speed = 4.0 # Limite da velocidade angular de saída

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
        self.last_angular_z_command = 0.0 
        self.last_linear_x_command = 0.0
        self.current_linear_error = 0.0 
        self.last_sensor_values = [0] * len(self.sensor_weights)

        # --- Configuração dos Sistemas Fuzzy ---
        self.sim_angular = None
        self.sim_linear = None
        self.setup_fuzzy_controllers()
        
        # --- Publicadores e Subscritores ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.sensor_sub = rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)
        
        # --- Controle de estado e coleta de dados ---
        self.pid_enabled = False 
        self.data_logging = []

        rospy.loginfo("Nó do controlador Fuzzy Duplo iniciado.")
        rospy.loginfo(msg_control)

        # --- Configuração para leitura de tecla ---
        self.settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        rospy.Timer(rospy.Duration(0.1), self.key_check_callback)
        rospy.on_shutdown(self.shutdown_hook)

    def setup_fuzzy_controllers(self):
        # ==============================================================================
        # 1. CONFIGURAÇÃO DO CONTROLADOR ANGULAR
        # ==============================================================================
        
        error_ang_range = [-50.0, 50.0] 
        err_ang = ctrl.Antecedent(np.arange(error_ang_range[0], error_ang_range[1] + 1e-9, 0.1), 'error_angular')
        
        ang_vel_range = [-4.5, 4.5]
        out_ang = ctrl.Consequent(np.arange(ang_vel_range[0], ang_vel_range[1] + 1e-9, 0.01), 'angular_velocity')

        # Funções de Pertinência Angular
        err_ang['E_ExtremoNeg'] = fuzz.trapmf(err_ang.universe, [-45.0, -40.0, -3.5, -3.0])
        err_ang['E_AltoNeg']    = fuzz.trimf(err_ang.universe, [-3.5, -3.0, -2.5])
        err_ang['E_MedioNeg']   = fuzz.trimf(err_ang.universe, [-3.0, -2.5, -1.5])
        err_ang['E_BaixoNeg']   = fuzz.trimf(err_ang.universe, [-2.0, -1.5, -0.5])
        err_ang['E_PequenoNeg'] = fuzz.trimf(err_ang.universe, [-1.5, -1.0, -0.1])
        err_ang['E_Zero']       = fuzz.trimf(err_ang.universe, [-0.5, 0.0, 0.5])
        err_ang['E_PequenoPos'] = fuzz.trimf(err_ang.universe, [0.1, 1.0, 1.5])
        err_ang['E_BaixoPos']   = fuzz.trimf(err_ang.universe, [0.5, 1.5, 2.0])
        err_ang['E_MedioPos']   = fuzz.trimf(err_ang.universe, [1.5, 2.5, 3.0])
        err_ang['E_AltoPos']    = fuzz.trimf(err_ang.universe, [2.5, 3.2, 3.5])
        err_ang['E_ExtremoPos'] = fuzz.trapmf(err_ang.universe, [3.0, 3.5, 40.0, 45.0])

        out_ang['VE_Forte_Max'] = fuzz.trimf(out_ang.universe, [3.5, 4.0, 4.5])
        out_ang['VE_Forte']     = fuzz.trimf(out_ang.universe, [2.5, 3.2, 3.5])
        out_ang['VE_Medio']     = fuzz.trimf(out_ang.universe, [1, 2.5, 3.0])
        out_ang['VE_Fraco']     = fuzz.trimf(out_ang.universe, [0.5, 1.0, 2])
        out_ang['VE_Min']       = fuzz.trimf(out_ang.universe, [0.1, 0.5, 1.0])
        out_ang['Reto']         = fuzz.trimf(out_ang.universe, [-0.2, 0.0, 0.2])
        out_ang['VD_Min']       = fuzz.trimf(out_ang.universe, [-1.0, -0.5, -0.1])
        out_ang['VD_Fraco']     = fuzz.trimf(out_ang.universe, [-2, -1.0, -0.5])
        out_ang['VD_Medio']     = fuzz.trimf(out_ang.universe, [-3.0, -2.5, -1])
        out_ang['VD_Forte']     = fuzz.trimf(out_ang.universe, [-3.5, -3.2, -2.5])
        out_ang['VD_Forte_Max'] = fuzz.trimf(out_ang.universe, [-4.5, -4.0, -3.5])

        rules_ang = [
            ctrl.Rule(err_ang['E_ExtremoNeg'], out_ang['VE_Forte_Max']),
            ctrl.Rule(err_ang['E_AltoNeg'], out_ang['VE_Forte']),
            ctrl.Rule(err_ang['E_MedioNeg'], out_ang['VE_Medio']),
            ctrl.Rule(err_ang['E_BaixoNeg'], out_ang['VE_Fraco']),
            ctrl.Rule(err_ang['E_PequenoNeg'], out_ang['VE_Min']),
            ctrl.Rule(err_ang['E_Zero'], out_ang['Reto']),
            ctrl.Rule(err_ang['E_PequenoPos'], out_ang['VD_Min']),
            ctrl.Rule(err_ang['E_BaixoPos'], out_ang['VD_Fraco']),
            ctrl.Rule(err_ang['E_MedioPos'], out_ang['VD_Medio']),
            ctrl.Rule(err_ang['E_AltoPos'], out_ang['VD_Forte']),
            ctrl.Rule(err_ang['E_ExtremoPos'], out_ang['VD_Forte_Max'])
        ]

        ang_ctrl = ctrl.ControlSystem(rules_ang)
        self.sim_angular = ctrl.ControlSystemSimulation(ang_ctrl)

        # ==============================================================================
        # 2. CONFIGURAÇÃO DO CONTROLADOR LINEAR
        # ==============================================================================
        
        err_lin_universe = np.arange(0, 7.0, 0.1)
        err_lin = ctrl.Antecedent(err_lin_universe, 'error_linear_abs')

        out_lin_universe = np.arange(0, 101, 1)
        out_lin = ctrl.Consequent(out_lin_universe, 'speed_percentage')

        err_lin['Faixa_0_0.6'] = fuzz.trapmf(err_lin.universe, [0.0, 0.0, 0.6, 0.65])
        err_lin['Faixa_0.6_1.2'] = fuzz.trapmf(err_lin.universe, [0.55, 0.6, 1.2, 1.25])
        err_lin['Faixa_1.2_1.8'] = fuzz.trapmf(err_lin.universe, [1.15, 1.2, 1.8, 1.85])
        err_lin['Faixa_1.8_2.4'] = fuzz.trapmf(err_lin.universe, [1.75, 1.8, 2.4, 2.45])
        err_lin['Faixa_2.4_3.0'] = fuzz.trapmf(err_lin.universe, [2.35, 2.4, 3.0, 3.05])
        err_lin['Faixa_3.0_3.6'] = fuzz.trapmf(err_lin.universe, [2.95, 3.0, 3.6, 3.65])
        err_lin['Faixa_3.6_4.2'] = fuzz.trapmf(err_lin.universe, [3.55, 3.6, 4.2, 4.25])
        err_lin['Faixa_4.2_4.8'] = fuzz.trapmf(err_lin.universe, [4.15, 4.2, 4.8, 4.85])
        err_lin['Faixa_4.8_5.4'] = fuzz.trapmf(err_lin.universe, [4.75, 4.8, 5.4, 5.45])
        err_lin['Faixa_5.4_6.0'] = fuzz.trapmf(err_lin.universe, [5.35, 5.4, 7.0, 7.0])

        out_lin['P_100']   = fuzz.trimf(out_lin.universe, [99, 100, 100])
        out_lin['P_94_28'] = fuzz.trimf(out_lin.universe, [93, 94.28, 95.5])
        out_lin['P_89_22'] = fuzz.trimf(out_lin.universe, [88, 89.22, 90.5])
        out_lin['P_84_19'] = fuzz.trimf(out_lin.universe, [83, 84.19, 85.5])
        out_lin['P_77_61'] = fuzz.trimf(out_lin.universe, [76, 77.61, 79])
        out_lin['P_69_19'] = fuzz.trimf(out_lin.universe, [68, 69.19, 70.5])
        out_lin['P_64_16'] = fuzz.trimf(out_lin.universe, [63, 64.16, 65.5])
        out_lin['P_59_15'] = fuzz.trimf(out_lin.universe, [58, 59.15, 60.5])
        out_lin['P_54_14'] = fuzz.trimf(out_lin.universe, [53, 54.14, 55.5])
        out_lin['P_47_01'] = fuzz.trimf(out_lin.universe, [46, 47.01, 48.5])

        rules_lin = [
            ctrl.Rule(err_lin['Faixa_0_0.6'], out_lin['P_100']),
            ctrl.Rule(err_lin['Faixa_0.6_1.2'], out_lin['P_94_28']),
            ctrl.Rule(err_lin['Faixa_1.2_1.8'], out_lin['P_89_22']),
            ctrl.Rule(err_lin['Faixa_1.8_2.4'], out_lin['P_84_19']),
            ctrl.Rule(err_lin['Faixa_2.4_3.0'], out_lin['P_77_61']),
            ctrl.Rule(err_lin['Faixa_3.0_3.6'], out_lin['P_69_19']),
            ctrl.Rule(err_lin['Faixa_3.6_4.2'], out_lin['P_64_16']),
            ctrl.Rule(err_lin['Faixa_4.2_4.8'], out_lin['P_59_15']),
            ctrl.Rule(err_lin['Faixa_4.8_5.4'], out_lin['P_54_14']),
            ctrl.Rule(err_lin['Faixa_5.4_6.0'], out_lin['P_47_01']),
        ]

        lin_ctrl = ctrl.ControlSystem(rules_lin)
        self.sim_linear = ctrl.ControlSystemSimulation(lin_ctrl)


    def key_check_callback(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            self.key_handler(key)

    def key_handler(self, key):
        if key == 's':
            self.pid_enabled = not self.pid_enabled
            if self.pid_enabled:
                rospy.loginfo("Controle FUZZY ATIVADO.")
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
        
        # --- CÁLCULO DO ERRO ANGULAR: SOMA / (N-1) ---
        if active_sensors_count > 1:
            error_angular = total_weighted_sum / (active_sensors_count - 1)
        elif active_sensors_count == 1:
            error_angular = total_weighted_sum
        else:
            error_angular = 0.0

        # --- CÁLCULO DO ERRO LINEAR: MÉDIA ARITMÉTICA SIMPLES ---
        if active_sensors_count > 0:
            error_linear_raw = total_weighted_sum / active_sensors_count
        else:
            error_linear_raw = 0.0
        
        # A entrada para o fuzzy linear é o MÓDULO (valor absoluto)
        error_linear_abs = abs(error_linear_raw)
        
        self.current_linear_error = error_linear_raw 

        twist_cmd = Twist()
        
        if self.pid_enabled:
            
            if active_sensors_count > 0:
                # --- Computação Fuzzy Angular ---
                self.sim_angular.input['error_angular'] = error_angular
                
                # --- Computação Fuzzy Linear ---
                self.sim_linear.input['error_linear_abs'] = error_linear_abs

                try:
                    # Computar Angular
                    self.sim_angular.compute()
                    angular_z_output = self.sim_angular.output['angular_velocity']
                    angular_z_output = max(min(angular_z_output, self.max_angular_speed), -self.max_angular_speed)
                    
                    # Computar Linear
                    self.sim_linear.compute()
                    speed_percent = self.sim_linear.output['speed_percentage']
                    
                    # --- NOVA LÓGICA DE MAPEAMENTO DE VELOCIDADE ---
                    # 0% no Fuzzy = min_linear_speed_ms (0.1)
                    # 100% no Fuzzy = max_linear_speed_ms (0.62)
                    linear_range = self.max_linear_speed_ms - self.min_linear_speed_ms
                    linear_x_output = self.min_linear_speed_ms + (linear_range * (speed_percent / 100.0))

                    # Atualizar comandos finais
                    self.last_angular_z_command = angular_z_output
                    self.last_linear_x_command = linear_x_output
                    
                    rospy.loginfo(f"DETECÇÃO: ErrAng: {error_angular:.2f} | ErrLin(Abs): {error_linear_abs:.2f} | AngZ: {angular_z_output:.2f} | LinX: {linear_x_output:.2f} ({speed_percent:.1f}%)")

                except ValueError as e:
                    rospy.logwarn(f"Erro Fuzzy: {e}. Usando últimos comandos.")
                    angular_z_output = self.last_angular_z_command
                    linear_x_output = self.last_linear_x_command
                    
            else: # Linha perdida
                # Mantém a última angular e PARA a linear (0.0) para segurança
                angular_z_output = self.last_angular_z_command 
                linear_x_output = 0.0
                rospy.logwarn("Linha NÃO DETECTADA. Mantendo virada, parando linear.")
            
            twist_cmd.linear.x = linear_x_output
            twist_cmd.angular.z = angular_z_output

        else:
            twist_cmd.linear.x = 0.0
            twist_cmd.angular.z = 0.0
            self.last_angular_z_command = 0.0 
            self.last_linear_x_command = 0.0
            
            angular_z_output = 0.0 
            linear_x_output = 0.0

        self.linear_x_output = linear_x_output # Para Log
        self.cmd_vel_pub.publish(twist_cmd)
        
        # --- Log e Coleta de Dados ---
        if self.pid_enabled: 
            self.data_logging.append([
                rospy.get_time(),
                *self.last_sensor_values,
                self.current_linear_error, # Erro Linear (com sinal)
                angular_z_output,
                linear_x_output
            ])


    def save_data_to_file(self):
        if not self.data_logging:
            rospy.logwarn("Nenhum dado coletado para salvar ou calcular RMSE.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"line_follower_data_dual_fuzzy_{timestamp}.csv"
        
        header = [
            "timestamp",
            *[f"sensor_{i}" for i in range(len(self.last_sensor_values))],
            "error", # Erro do controlador linear
            "angular_z_output",
            "linear_x_output"
        ]

        try:
            with open(filename, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(header)
                writer.writerows(self.data_logging)
            rospy.loginfo(f"Dados salvos em: {filename}")

            # RMSE calculado sobre o erro linear
            sum_squared_error_for_rmse = sum([(entry[len(self.last_sensor_values) + 1])**2 for entry in self.data_logging])
            error_sample_count_for_rmse = len(self.data_logging)

            if error_sample_count_for_rmse > 0:
                mean_squared_error = sum_squared_error_for_rmse / error_sample_count_for_rmse
                rmse = math.sqrt(mean_squared_error)
                rospy.loginfo(f"RMSE (Erro Linear) calculado: {rmse:.4f}")
                
                rmse_msg = Float64()
                rmse_msg.data = rmse
                self.rmse_pub.publish(rmse_msg)
            else:
                rospy.logwarn("Nenhum dado coletado para calcular RMSE.")

        except Exception as e:
            rospy.logerr(f"Erro ao salvar dados: {e}")


    def shutdown_hook(self):
        rospy.loginfo("Nó encerrando.")
        if self.pid_enabled or self.data_logging:
             self.save_data_to_file()
        
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        rospy.loginfo("Configurações do terminal restauradas.")
        
if __name__ == '__main__':
    try:
        controller = LineFollowerDualFuzzy()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass