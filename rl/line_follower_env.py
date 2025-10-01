# rl/line_follower_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rospy
from std_msgs.msg import Int32MultiArray
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

import time

class LineFollowerEnv(gym.Env):
    def __init__(self):
        super(LineFollowerEnv, self).__init__()

        # --- Espaço de observações (13 sensores binários) ---
        self.observation_space = spaces.Box(low=0, high=1, shape=(13,), dtype=np.int32)

        # --- Espaço de ações (vel_linear, vel_angular) ---
        self.max_v = 0.5  # m/s
        self.max_w = 4.0  # rad/s
        self.action_space = spaces.Box(
            low=np.array([0.0, -self.max_w]),
            high=np.array([self.max_v, self.max_w]),
            dtype=np.float32
        )

        # ROS setup
        rospy.init_node("line_follower_env", anonymous=True)

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/sensors", Int32MultiArray, self._sensor_callback)

        self.sensors = np.zeros(13, dtype=np.int32)
        self.done = False

        # Para reset: odometria inicial
        rospy.Subscriber("/odom", Odometry, self._odom_callback)
        self.odom = None

    def _sensor_callback(self, msg):
        self.sensors = np.array(msg.data, dtype=np.int32)

    def _odom_callback(self, msg):
        self.odom = msg.pose.pose

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Resetar simulação (pode usar rosservice gazebo/reset_simulation se quiser)
        rospy.wait_for_service("/gazebo/reset_simulation")
        from std_srvs.srv import Empty
        reset_sim = rospy.ServiceProxy("/gazebo/reset_simulation", Empty)
        reset_sim()

        time.sleep(1.0)

        obs = self.sensors.copy()
        self.done = False
        return obs, {}

    def step(self, action):
        twist = Twist()
        twist.linear.x = float(action[0])
        twist.angular.z = float(action[1])
        self.cmd_pub.publish(twist)

        # Espera um pouco para atualizar sensores
        rospy.sleep(0.1)

        obs = self.sensors.copy()

        # --- Função de recompensa simples ---
        if np.sum(obs) > 0:
            reward = 1.0
        else:
            reward = -5.0
            self.done = True

        return obs, reward, self.done, False, {}
