#!/usr/bin/env python3
import rospy
from std_msgs.msg import Int32MultiArray
from geometry_msgs.msg import Twist

class LineFollowerPID:
    def __init__(self):
        rospy.init_node("line_follower_pid")

        # --- Parâmetros Configuráveis ---
        self.kp = rospy.get_param("~kp", 0.8)  # Ganho Proporcional
        self.ki = rospy.get_param("~ki", 0.001) # Ganho Integral
        self.kd = rospy.get_param("~kd", 0.1)  # Ganho Derivativo
        self.base_speed = rospy.get_param("~base_speed", 0.1) # Velocidade linear base (m/s)
        self.max_angular_speed = rospy.get_param("~max_angular_speed", 1.0) # Velocidade angular máxima (rad/s)
        self.sensor_topic = rospy.get_param("~sensor_topic", "/line_sensors")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        self.num_sensors = 13 # Baseado no sensor_processor.py
        # Pesos para cálculo do erro (ajuste conforme necessário)
        # Ex: [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
        # Índices: 6  5   4   3   2   1  0  7  8  9  10 11 12 (Esquerda -> Direita)
        self.weights = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
        # -----------------------------

        # Variáveis do PID
        self.last_error = 0.0
        self.integral = 0.0
        self.last_time = rospy.Time.now()

        # Publicador para comandos de velocidade
        self.cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)

        # Subscritor para os sensores de linha
        rospy.Subscriber(self.sensor_topic, Int32MultiArray, self.sensor_callback)

        rospy.loginfo("Controlador PID Seguidor de Linha iniciado.")
        rospy.loginfo(f"Kp: {self.kp}, Ki: {self.ki}, Kd: {self.kd}")
        rospy.loginfo(f"Velocidade Base: {self.base_speed}")

    def sensor_callback(self, msg):
        current_time = rospy.Time.now()
        dt = (current_time - self.last_time).to_sec()
        if dt == 0:
            return # Evita divisão por zero

        sensor_values = msg.data
        if len(sensor_values) != self.num_sensors:
            rospy.logwarn_throttle(5, f"Número incorreto de sensores recebido: {len(sensor_values)}, esperado: {self.num_sensors}")
            return

        # --- Cálculo do Erro Ponderado ---
        error_sum = 0.0
        weight_sum = 0.0
        active_sensors = sum(sensor_values)

        if active_sensors > 0:
            # Mapeia os índices da lista de sensores para os pesos
            # Esquerda (índices 1-6) -> pesos negativos
            # Centro (índice 0) -> peso 0
            # Direita (índices 7-12) -> pesos positivos
            for i in range(self.num_sensors):
                if i == 0: # Sensor central
                    weight_index = 6
                elif 1 <= i <= 6: # Sensores esquerdos
                    weight_index = 6 - i
                else: # Sensores direitos (7 a 12)
                    weight_index = i # Os pesos já começam em 1 para o índice 7
                
                error_sum += self.weights[weight_index] * sensor_values[i]
                weight_sum += sensor_values[i]
            
            current_error = error_sum / weight_sum
            self.last_error = current_error # Atualiza o último erro válido
        else:
            # Se nenhum sensor detecta a linha, usa o último erro conhecido
            # (ou poderia implementar uma estratégia de busca)
            current_error = self.last_error 
            rospy.logwarn_throttle(1, "Nenhum sensor detectando a linha!")
        # ----------------------------------

        # --- Cálculo do PID ---
        self.integral += current_error * dt
        # Limita o termo integral para evitar windup
        self.integral = max(min(self.integral, 5.0), -5.0) 

        derivative = (current_error - self.last_error) / dt
        # ---------------------

        # --- Cálculo da Saída de Controle (Velocidade Angular) ---
        angular_velocity = -(self.kp * current_error + self.ki * self.integral + self.kd * derivative)
        # Limita a velocidade angular
        angular_velocity = max(min(angular_velocity, self.max_angular_speed), -self.max_angular_speed)
        # -------------------------------------------------------

        # Cria e publica a mensagem Twist
        twist_msg = Twist()
        twist_msg.linear.x = self.base_speed if active_sensors > 0 else 0.0 # Para se nenhum sensor detectar
        twist_msg.angular.z = angular_velocity
        self.cmd_pub.publish(twist_msg)

        # Atualiza variáveis para a próxima iteração
        # self.last_error = current_error # Movido para dentro do if active_sensors > 0
        self.last_time = current_time

        # rospy.loginfo(f"Erro: {current_error:.2f}, Integral: {self.integral:.2f}, Derivada: {derivative:.2f}, AngularVel: {angular_velocity:.2f}")

if __name__ == '__main__':
    try:
        controller = LineFollowerPID()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass

