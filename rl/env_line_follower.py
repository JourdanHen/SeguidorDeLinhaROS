import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32MultiArray
from std_srvs.srv import Empty
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState

class LineFollowerEnv(gym.Env):
    """
    Ambiente RL p/ seguidor de linha no Gazebo/ROS.
    Observação: 13 sensores binários + erro normalizado = 14 floats
    Ação: angular_z contínuo em [-max_angular, max_angular]; linear_x fixo
    """

    metadata = {"render_modes": []}

    def __init__(self,
                 robot_name="robo_seguidor_linha",  
                 linear_speed=0.5,
                 max_angular=4.0,
                 step_hz=10.0,
                 episode_max_steps=1200,
                 lost_line_max_steps=12,
                 init_pose=(0.0, 0.0, 0.0)):
        super().__init__()

        # --- ROS ---
        if not rospy.core.is_initialized():
            rospy.init_node("line_follower_env", anonymous=True, disable_signals=True)

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self._sensors = np.zeros(13, dtype=np.int32)
        self._error = 0.0
        self._new_obs = False

        rospy.Subscriber("/line_sensors", Int32MultiArray, self._sensor_cb)

        # Serviços do Gazebo
        rospy.wait_for_service("/gazebo/reset_world")
        rospy.wait_for_service("/gazebo/set_model_state")
        rospy.wait_for_service("/gazebo/pause_physics")
        rospy.wait_for_service("/gazebo/unpause_physics")
        self.reset_world = rospy.ServiceProxy("/gazebo/reset_world", Empty)
        self.set_model_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.pause_physics = rospy.ServiceProxy("/gazebo/pause_physics", Empty)
        self.unpause_physics = rospy.ServiceProxy("/gazebo/unpause_physics", Empty)

        # --- Espaços Gym ---
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Box(low=np.array([-max_angular], dtype=np.float32),
                                       high=np.array([ max_angular], dtype=np.float32),
                                       shape=(1,), dtype=np.float32)

        # --- Hyperparams do ambiente ---
        self.robot_name = robot_name
        self.linear_speed = float(linear_speed)
        self.max_angular = float(max_angular)
        self.dt = 1.0 / float(step_hz)
        self.episode_max_steps = int(episode_max_steps)
        self.lost_line_max_steps = int(lost_line_max_steps)
        self.init_pose = init_pose  # (x, y, yaw)

        # Estado interno
        self._last_action = 0.0
        self._step_count = 0
        self._lost_count = 0

        # Pesos dos sensores p/ cálculo de erro (compatível com PID)
        self.sensor_weights = np.array([0,-1,-2,-3,-4,-5,-6, 1,2,3,4,5,6], dtype=np.float32)

    # ---------- Callbacks e utilidades ----------
    def _sensor_cb(self, msg):
        arr = np.array(msg.data, dtype=np.int32)
        if arr.size != 13:
            return
        self._sensors = arr
        active = np.where(self._sensors == 1)[0]
        self._error = float(np.mean(self.sensor_weights[active])) if active.size > 0 else 0.0
        self._new_obs = True

    def _get_obs(self):
        sensors = self._sensors.astype(np.float32)            # 0/1
        err_norm = np.clip(self._error / 6.0, -1.0, 1.0)      # [-1, 1]
        return np.concatenate([sensors, np.array([err_norm], dtype=np.float32)], axis=0)

    def _send_cmd(self, angular_z):
        tw = Twist()
        tw.linear.x = self.linear_speed
        tw.angular.z = float(np.clip(angular_z, -self.max_angular, self.max_angular))
        self.cmd_pub.publish(tw)

    def _hard_stop(self):
        tw = Twist()
        tw.linear.x = 0.0
        tw.angular.z = 0.0
        for _ in range(4):
            self.cmd_pub.publish(tw)
            rospy.sleep(0.02)

    # ---------- Gym API ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Pausa e reseta o mundo
        try:
            self.pause_physics()
        except Exception:
            pass
        self._hard_stop()
        self.reset_world()

        # Seta pose inicial do robô
        x, y, yaw = self.init_pose
        state = ModelState()
        state.model_name = self.robot_name
        state.pose.position.x = x
        state.pose.position.y = y
        state.pose.position.z = 0.0
        # Converte yaw para quaternion simples (roll=pitch=0)
        import math
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        state.pose.orientation.z = sy
        state.pose.orientation.w = cy
        state.twist.linear.x = 0.0
        state.twist.angular.z = 0.0
        self.set_model_state(state)

        # Libera a física
        try:
            self.unpause_physics()
        except Exception:
            pass

        # Espera primeira observação
        self._new_obs = False
        t0 = rospy.Time.now().to_sec()
        while not self._new_obs and (rospy.Time.now().to_sec() - t0) < 1.0:
            rospy.sleep(0.01)

        self._step_count = 0
        self._lost_count = 0
        self._last_action = 0.0

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        self._step_count += 1
        ang = float(action[0])
        self._send_cmd(ang)
        rospy.sleep(self.dt)

        obs = self._get_obs()
        err = float(obs[-1]) * 6.0
        on_line = (self._sensors.sum() > 0)

        # Recompensa
        alive_bonus = 0.10
        k_err = 0.05
        k_smooth = 0.002
        delta_a = abs(ang - self._last_action)
        reward = alive_bonus - k_err * abs(err) - k_smooth * delta_a

        if on_line:
            self._lost_count = 0
        else:
            self._lost_count += 1
            reward -= 0.5  # forte penalidade enquanto está "cego"

        terminated = False
        truncated = False

        if self._lost_count >= self.lost_line_max_steps:
            reward -= 5.0
            terminated = True

        if self._step_count >= self.episode_max_steps:
            truncated = True

        self._last_action = ang
        info = {"error": err, "lost_count": self._lost_count}
        return obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        try:
            self.pause_physics()
        except Exception:
            pass
        self._hard_stop()
