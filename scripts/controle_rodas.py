#!/usr/bin/env python3
import rospy
from std_msgs.msg import Float64

rospy.init_node('controle_rodas')

pub_esq = rospy.Publisher('/robo_seguidor/roda_esquerda_controller/command', Float64, queue_size=1)
pub_dir = rospy.Publisher('/robo_seguidor/roda_direita_controller/command', Float64, queue_size=1)

rate = rospy.Rate(10)
while not rospy.is_shutdown():
    pub_esq.publish(50.0)  # Velocidade em rad/s
    pub_dir.publish(50.0)
    rate.sleep()