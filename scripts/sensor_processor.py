#!/usr/bin/env python3
import rospy
import cv2 
import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import Int32MultiArray

class SensorProcessor:
    def __init__(self):
        self.sensor_names = [
            'sensor_center',
            'sensor_left1',
            'sensor_left2',
            'sensor_left3',
            'sensor_left4',
            'sensor_left5',
            'sensor_left6',
            'sensor_right1',
            'sensor_right2',
            'sensor_right3',
            'sensor_right4',
            'sensor_right5',
            'sensor_right6'
            # Adicione mais nomes
        ]
        
        self.threshold = 200  # Ajuste conforme necessário
        self.sensor_values = [0]*len(self.sensor_names)
        
        for i, name in enumerate(self.sensor_names):
            rospy.Subscriber(
                f"/{name}/image_raw",
                Image,
                self.callback,
                callback_args=i
            )
            
        self.pub = rospy.Publisher("/line_sensors", Int32MultiArray, queue_size=1)
        
    def callback(self, msg, index):
        try:
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            self.sensor_values[index] = 1 if np.mean(gray) > self.threshold else 0
            
            # Publicar sempre que receber nova leitura
            output = Int32MultiArray()
            output.data = self.sensor_values
            self.pub.publish(output)
            
        except Exception as e:
            rospy.logerr(f"Erro no sensor {self.sensor_names[index]}: {str(e)}")

if __name__ == '__main__':
    rospy.init_node('sensor_processor')
    sp = SensorProcessor()
    rospy.spin()