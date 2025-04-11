#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64
import sys, tty, termios

def get_key():
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch

def teleop():
    # ... (mantenha o resto do código)
    
    while not rospy.is_shutdown():
        key = get_key()
        if key == '\x1b':  # Teclas de seta
            key += sys.stdin.read(2)
        
        # Frente
        if key == '\x1b[A':
            pub_left.publish(vel)
            pub_right.publish(vel)
        # Ré
        elif key == '\x1b[B':
            pub_left.publish(-vel)
            pub_right.publish(-vel)
        # Esquerda
        elif key == '\x1b[D':
            pub_left.publish(-vel)
            pub_right.publish(vel)
        # Direita
        elif key == '\x1b[C':
            pub_left.publish(vel)
            pub_right.publish(-vel)
        # Parar
        elif key == ' ':
            pub_left.publish(0.0)
            pub_right.publish(0.0)
        # Sair
        elif key == 'q':
            break