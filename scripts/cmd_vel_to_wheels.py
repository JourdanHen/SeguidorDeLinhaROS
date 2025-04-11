#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64

class CmdVelConverter:
    def __init__(self):
        rospy.init_node('cmd_vel_converter')
        
        # Parâmetros do robô (ajuste conforme suas medidas)
        self.wheel_radius = 0.05  # Raio da roda em metros
        self.wheel_separation = 0.20  # Distância entre as rodas em metros
        
        # Publicadores para as rodas
        self.left_wheel_pub = rospy.Publisher('/roda_esquerda_controller/command', Float64, queue_size=1)
        self.right_wheel_pub = rospy.Publisher('/roda_direita_controller/command', Float64, queue_size=1)
        
        # Subscriber para /cmd_vel
        rospy.Subscriber('/cmd_vel', Twist, self.cmd_vel_callback)
        
    def cmd_vel_callback(self, msg):
        # Convertendo velocidade linear e angular para velocidades das rodas
        linear_vel = msg.linear.x
        angular_vel = msg.angular.z
        
        # Fórmula para robô diferencial
        left_wheel_vel = (linear_vel - (angular_vel * self.wheel_separation / 2)) / self.wheel_radius
        right_wheel_vel = (linear_vel + (angular_vel * self.wheel_separation / 2)) / self.wheel_radius
        
        # Publicando velocidades
        self.left_wheel_pub.publish(left_wheel_vel)
        self.right_wheel_pub.publish(right_wheel_vel)

if __name__ == '__main__':
    try:
        converter = CmdVelConverter()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass