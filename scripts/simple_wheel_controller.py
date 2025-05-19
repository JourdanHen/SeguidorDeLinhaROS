#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64
import math

class TeleopToWheels:
    def __init__(self):
        # Parâmetros do robô
        self.wheel_radius = 0.028  # Raio da roda em metros
        self.wheel_separation = 0.128  # Distância entre as rodas
        self.effort_multiplier = 10.0  # Multiplicador para converter velocidade em esforço
        
        # Publicadores para os controladores das rodas
        self.pub_left = rospy.Publisher('/roda_esquerda_controller/command', Float64, queue_size=10)
        self.pub_right = rospy.Publisher('/roda_direita_controller/command', Float64, queue_size=10)
        
        # Subscritor para mensagens de teleoperação
        rospy.Subscriber('/cmd_vel', Twist, self.cmd_vel_callback)
        
        rospy.loginfo("Nó de conversão teleop para rodas iniciado")
        
    def cmd_vel_callback(self, msg):
        # Extrai velocidades linear e angular da mensagem Twist
        linear_x = msg.linear.x
        angular_z = msg.angular.z
        
        # Calcula velocidades das rodas usando modelo cinemático diferencial
        left_wheel_velocity = (linear_x - angular_z * self.wheel_separation / 2) / self.wheel_radius
        right_wheel_velocity = (linear_x + angular_z * self.wheel_separation / 2) / self.wheel_radius
        
        # Converte velocidade em esforço (torque)
        left_effort = left_wheel_velocity * self.effort_multiplier
        right_effort = right_wheel_velocity * self.effort_multiplier
        
        # Cria e publica mensagens para os controladores
        left_msg = Float64()
        right_msg = Float64()
        left_msg.data = left_effort
        right_msg.data = right_effort
        
        self.pub_left.publish(left_msg)
        self.pub_right.publish(right_msg)
        
        rospy.loginfo(f"Esforços: Esquerda={left_effort:.2f}, Direita={right_effort:.2f}")

if __name__ == '__main__':
    rospy.init_node('teleop_to_wheels')
    converter = TeleopToWheels()
    rospy.spin()
