#!/usr/bin/env python3
import rospy
import os
import sys
import select
import termios
import tty
import numpy as np
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray
from stable_baselines3 import PPO

class PPOControllerNode:
    def __init__(self,
                 model_path=None,
                 linear_speed=0.5,
                 max_angular=4.0):
        rospy.init_node("ppo_controller", anonymous=True)

        # Caminho padrão do modelo
        if model_path is None:
            pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(pkg_dir, "rl", "checkpoints", "ppo_line_follower_final.zip")

        if not os.path.exists(model_path):
            rospy.logerr(f"Modelo PPO não encontrado: {model_path}")
            rospy.signal_shutdown("Modelo PPO ausente.")
            return

        self.model = PPO.load(model_path, device="cpu")
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/line_sensors", Int32MultiArray, self.sensor_cb)

        self.linear_speed = float(linear_speed)
        self.max_angular = float(max_angular)
        self.sensor_weights = np.array([0,-1,-2,-3,-4,-5,-6, 1,2,3,4,5,6], dtype=np.float32)
        self.sensors = np.zeros(13, dtype=np.int32)
        self.error = 0.0
        self.have_obs = False

        # Toggle via teclado
        self.is_running = False
        self.settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        rospy.Timer(rospy.Duration(0.1), self._key_timer)

        rospy.on_shutdown(self._on_shutdown)
        rospy.loginfo("PPO controller pronto. Use 's' para ligar/desligar, 'q' para sair.")

    def _key_timer(self, event):
        if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
            key = sys.stdin.read(1)
            if key == 's':
                self.is_running = not self.is_running
                if self.is_running:
                    rospy.loginfo("RL ATIVADO.")
                else:
                    rospy.loginfo("RL DESATIVADO. Robô PARADO.")
                    self._publish_stop()
            elif key == 'q':
                rospy.loginfo("Encerrando nó PPO.")
                rospy.signal_shutdown("Usuário solicitou encerramento.")
            else:
                rospy.loginfo("Comandos: 's' (liga/desliga), 'q' (sair).")

    def sensor_cb(self, msg):
        arr = np.array(msg.data, dtype=np.int32)
        if arr.size != 13:
            return
        self.sensors = arr
        active = np.where(self.sensors == 1)[0]
        self.error = float(np.mean(self.sensor_weights[active])) if active.size > 0 else 0.0
        self.have_obs = True

    def spin(self, rate_hz=20.0):
        r = rospy.Rate(rate_hz)
        while not rospy.is_shutdown():
            if not self.have_obs or not self.is_running:
                r.sleep()
                continue

            obs = self._build_obs()
            action, _ = self.model.predict(obs, deterministic=True)
            ang = float(np.clip(action[0], -self.max_angular, self.max_angular))
            self._publish_cmd(ang)
            r.sleep()

    def _build_obs(self):
        sensors = self.sensors.astype(np.float32)
        err_norm = np.clip(self.error / 6.0, -1.0, 1.0)
        return np.concatenate([sensors, np.array([err_norm], dtype=np.float32)], axis=0)

    def _publish_cmd(self, angular):
        tw = Twist()
        tw.linear.x = self.linear_speed
        tw.angular.z = angular
        self.cmd_pub.publish(tw)

    def _publish_stop(self):
        tw = Twist()
        tw.linear.x = 0.0
        tw.angular.z = 0.0
        self.cmd_pub.publish(tw)

    def _on_shutdown(self):
        try:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        except Exception:
            pass
        self._publish_stop()
        rospy.loginfo("PPO controller finalizado.")

if __name__ == "__main__":
    node = PPOControllerNode()
    node.spin()
