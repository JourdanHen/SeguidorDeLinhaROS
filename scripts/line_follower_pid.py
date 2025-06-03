#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray, Float64

class LineFollowerPID:
    def __init__(self):
        rospy.init_node('line_follower_pid', anonymous=True)

        # --- Parâmetros do Robô ---
        self.linear_speed = 0.1  # Velocidade linear base do robô (m/s)
        self.wheel_radius = 0.028  # Raio da roda em metros (do seu simple_wheel_controller)
        self.wheel_separation = 0.128  # Distância entre as rodas (do seu simple_wheel_controller)

        # --- Ganhos PID ---
        # Ajuste esses valores para o comportamento desejado do robô
        # P: Aumenta a força da correção. Se muito alto, o robô oscila.
        # I: Ajuda a eliminar erros residuais. Se muito alto, causa overshoot e instabilidade lenta.
        # D: Suaviza a resposta, reduzindo oscilações. Se muito alto, causa jitter/ruído.
        self.Kp = 0.22  # Ganho Proporcional
        self.Ki = 0.001 # Ganho Integral (geralmente pequeno)
        self.Kd = 0.05 # Ganho Derivativo

        # --- Variáveis do PID ---
        self.last_error = 0.0
        self.integral_error = 0.0
        self.max_angular_speed = 3.5 # Limite para a velocidade angular (rad/s) para evitar rotações excessivas

        # --- Mapeamento de pesos dos sensores ---
        # O índice 0 é o sensor central.
        # Pesos negativos para sensores à esquerda, positivos para direita.
        # Aumente os valores absolutos para sensores mais distantes do centro.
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
        rospy.Subscriber('/line_sensors', Int32MultiArray, self.sensor_callback)
        
        rospy.loginfo("Nó do controlador PID de seguidor de linha iniciado.")

    def sensor_callback(self, msg):
        sensor_values = msg.data
        
        # --- 1. Calcular o Erro ---
        # O erro é a soma ponderada das leituras dos sensores
        current_error = 0.0
        active_sensors_count = 0
        
        # Iterar sobre os sensores e calcular o erro
        for i in range(len(sensor_values)):
            if sensor_values[i] == 1:  # Se o sensor detectar a linha branca
                current_error += self.sensor_weights[i]
                active_sensors_count += 1
        
        # Normalizar o erro (opcional, mas recomendado para estabilidade)
        # Se nenhum sensor estiver na linha, o erro pode ser 0 ou um valor que indica "perda de linha"
        if active_sensors_count == 0:
            # Se a linha for perdida, manter o último erro ou ir reto
            # Aqui, para simplificar, se não vê linha, mantemos a velocidade linear e sem correção angular
            # Você pode ajustar isso para uma estratégia de busca de linha (ex: girar no último sentido)
            angular_z = 0.0 
            rospy.logwarn("Linha não detectada. Robô pode estar perdido.")
        else:
            # O erro é a soma ponderada. Você pode dividir pelo número de sensores ativos
            # para normalizar, ou ajustar os pesos e Kp.
            # current_error /= active_sensors_count # Descomente para normalizar se precisar

            # --- 2. Calcular os Termos PID ---
            # Termo Proporcional
            proportional = self.Kp * current_error

            # Termo Integral (acumula erros passados para corrigir desvios persistentes)
            self.integral_error += current_error
            # Limitar o erro integral para evitar "wind-up"
            if self.integral_error > 50: self.integral_error = 50
            if self.integral_error < -50: self.integral_error = -50
            integral = self.Ki * self.integral_error

            # Termo Derivativo (reage à taxa de mudança do erro para suavizar a resposta)
            derivative = self.Kd * (current_error - self.last_error)
            self.last_error = current_error

            # --- 3. Calcular a Velocidade Angular de Saída ---
            angular_z = -(proportional + integral + derivative)

            # Limitar a velocidade angular para evitar movimentos bruscos
            angular_z = max(min(angular_z, self.max_angular_speed), -self.max_angular_speed)
        
        # --- 4. Publicar Comandos de Velocidade ---
        twist_cmd = Twist()
        twist_cmd.linear.x = self.linear_speed
        twist_cmd.angular.z = angular_z
        
        self.cmd_vel_pub.publish(twist_cmd)
        
        # --- Logging para Depuração ---
        rospy.loginfo(f"Sensores: {sensor_values} | Erro: {current_error:.2f} | Angular Z: {angular_z:.2f}")

if __name__ == '__main__':
    try:
        controller = LineFollowerPID()
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("Nó PID de seguidor de linha encerrado.")