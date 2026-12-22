# SeguidorDeLinhaROS — Modelagem, Simulação e Controle de um Robô Seguidor de Linha (ROS 1 & Gazebo)

Pacote **ROS 1 Noetic** (`robo_seguidor_linha`) e ambiente de simulação física no **Gazebo Classic 11** desenvolvidos na **Universidade Federal de Minas Gerais (UFMG)** para modelagem dinâmica e comparação quantitativa de estratégias de controle clássicas e inteligentes (**PID/PD**, **Lógica Fuzzy**, **Redes Neurais MLP por *Behavioral Cloning*** e **Aprendizado por Reforço com PPO**) aplicadas ao robô móvel diferencial de competição **Pisca** (padrão **CoRA — Competição de Robôs Autônomos**).

---

## Publicações Acadêmicas e Evolução do Projeto

Este repositório reúne as duas etapas de pesquisa desenvolvidas sobre a plataforma (ambos os documentos completos estão disponíveis na pasta [`docs/`](docs/)):

### 1. Trabalho de Conclusão de Curso (TCC — Controle Simples: Velocidade Angular)
* **Documento:** [`docs/TCC_Jourdan_Pereira_UFMG_2025.pdf`](docs/TCC_Jourdan_Pereira_UFMG_2025.pdf)
* **Título:** *Modelagem e Simulação de um Robô Seguidor de Linha usando Técnicas de Controle PID, Lógica Fuzzy e Redes Neurais no ROS*
* **Autor:** Jourdan Henrique Martins Pereira (Engenharia de Sistemas — UFMG, Dezembro de 2025)
* **Orientação:** Prof. Dr. Rogério Rodrigues Lima (Orientador) e Prof. Dr. Gustavo Medeiros Freitas (Coorientador)
* **Escopo:** Modelagem CAD → URDF do robô **Pisca**, construção das pistas virtuais no Gazebo, infraestrutura de sensoriamento infravermelho simulado e comparação dos controladores **atuando exclusivamente sobre a velocidade angular ($\omega$)** com velocidade linear constante ($v \in \{0,30;\; 0,50;\; 0,55\}\text{ m/s}$):
  * `scripts/line_follower_pid.py` — Controlador PID clássico
  * `scripts/line_follower_fuzzy.py` — Controlador Fuzzy Mamdani SISO (11 regras)
  * `scripts/line_follower_nn.py` — Rede Neural MLP `(100, 50)` treinada por clonagem comportamental

### 2. Artigo Publicado na IEEE (Controle Duplo: Velocidades Angular e Linear)
* **Documento:** [`docs/Control_and_Simulation_of_a_Line_Follower_Robot_IEEE_2026.pdf`](docs/Control_and_Simulation_of_a_Line_Follower_Robot_IEEE_2026.pdf)
* **Título:** *Control and Simulation of a Line-Follower Robot* (`© 2026 IEEE`)
* **Autores:** Jourdan Henrique Martins Pereira, Rogério Rodrigues Lima e Gustavo Medeiros Freitas (UFMG)
* **Escopo:** Evolução direta do TCC na qual os controladores passam a **comandar simultaneamente a velocidade angular ($\omega$) e a velocidade linear ($v \in [0,10;\; 0,62]\text{ m/s}$)** — mantendo velocidade máxima nas retas e desacelerando suavemente ao entrar em curvas acentuadas:
  * `scripts/line_follower_multi_pid.py` — Controlador PD angular acoplado a controle P dinâmico de velocidade linear ([Vídeo da simulação](https://youtu.be/NtGkac9CcQw))
  * `scripts/line_follower_multi_fuzzy.py` — Arquitetura **Dual Fuzzy** com dois sistemas Mamdani desacoplados em paralelo ([Vídeo da simulação](https://youtu.be/pnKlnKgAPYo))
  * `scripts/line_follower_multi_nn.py` — Rede Neural **MLP Dual-Output** `(128, 64, 32)` com duas saídas contínuas $[\omega, v]$ ([Vídeo da simulação](https://youtu.be/qpXOUbHCI28))

---

## Arquitetura no ROS e Modelo Físico

```text
[Gazebo Classic 11 (Motor Físico ODE @ 1000 Hz + Pista Padrão CoRA 10x10m)]
   │
   ├── 13x libgazebo_ros_camera.so (32x32 px @ 30 Hz orientadas para o solo)
   │      └── /sensor_{center,left1..6,right1..6}/image_raw (sensor_msgs/Image)
   │                 │
   │                 ▼
   │      [scripts/sensor_processor.py] (OpenCV RGB→Gray, binarização threshold > 200)
   │                 │
   │                 ▼
   │          /line_sensors (std_msgs/Int32MultiArray — vetor binário de 13 posições)
   │                 │
   │                 ▼
   │      [Nó Controlador: PID | Fuzzy | MLP | Multi-PID | Dual-Fuzzy | Dual-NN | PPO]
   │                 │
   │                 ├──► Log de telemetria CSV + cálculo automático de RMSE
   │                 ▼
   │             /cmd_vel (geometry_msgs/Twist: linear.x, angular.z)
   │                 │
   │                 ▼
   │      [scripts/simple_wheel_controller.py] (Cinemática diferencial inversa)
   │                 │
   │                 ▼
   │      /roda_{esquerda,direita}_controller/command (std_msgs/Float64)
   │                 │
   └──► libgazebo_ros_control.so (VelocityJointInterface nas rodas esquerda e direita)
```

### Parâmetros Físicos do Robô *Pisca* (`urdf/robo.urdf`)
* **Massa da base:** `0,729 kg` (com tensor de inércia extraído do CAD)
* **Rodas diferenciais:** massa `0,01 kg` cada, raio $r = 0,028\text{ m}$ e distância entre rodas $L = 0,128\text{ m}$
* **Sensoriamento:** Matriz inferior com **13 sensores infravermelhos** simulados a `0,7 mm` do solo (`sensor_center`, `sensor_left1..6` e `sensor_right1..6`), associados ao vetor de pesos posicionais `[-6, -5, -4, -3, -2, -1, 0, +1, +2, +3, +4, +5, +6]`.

### Otimização de Desempenho e Fluidez no Gazebo (`Real Time Factor 1.00`)
O modelo CAD original do chassi (`meshes/Piscopata_sem_rodas.stl`) possui **307.822 triângulos** (~15 MB). Quando essa malha densa era utilizada diretamente na tag `<collision>` do `base_link`, o solver físico *single-thread* ODE precisava testar centenas de milhares de interseções triângulo-plano a `1.000 Hz`, reduzindo o *Real Time Factor (RTF)* da simulação para `~0.14–0.24`.

Para tornar a simulação fluida sem alterar a dinâmica nem o visual do robô:
1. **Colisão analítica no apoio frontal (`urdf/robo.urdf`):** Mantiveram-se **100% das malhas STL originais em `<visual>` e nas rodas**, substituindo apenas o `<collision>` do `base_link` por uma esfera primitiva posicionada exatamente nas coordenadas da sapata frontal do CAD (`xyz="0.0 -0.04855 0.005"`, `radius="0.006"`), preservando os coeficientes de atrito plástico ($\mu_1 = 0,3$, $\mu_2 = 0,25$) e a altura de repouso (`z = 0,00095 m`).
2. **Desativação de sombras redundantes (`worlds/pista.world`):** Configurado `<shadows>false</shadows>` para evitar passes extras de *shadow mapping* nas 13 câmeras sintéticas a `30 Hz`.
3. **Normalização de fim de linha (`.gitattributes`):** Garante quebras de linha `LF` nos scripts Python (`#!/usr/bin/env python3`) mesmo quando o repositório é clonado no Windows/WSL.

Com esses ajustes, o Gazebo roda cravado em **`Real Time Factor = 1.00` (~5,5× mais rápido)** mantendo **`99,87%` de equivalência dinâmica** com o modelo de colisão em malha completa.

---

## Resultados Experimentais Comparativos

### Fase 1 — TCC (Controle apenas Angular $\omega$, Velocidade Linear Fixa)

| Regime Linear | Controlador | Vel. Média (m/s) | Tempo de Volta (s) | RMSE |
| :--- | :--- | :---: | :---: | :---: |
| **$v = 0,30\text{ m/s}$** | PID (`line_follower_pid.py`) | 0,2995 | 176,37 | **0,8787** |
| **$v = 0,30\text{ m/s}$** | Rede Neural MLP (`line_follower_nn.py`) | 0,2994 | 175,17 | 0,9328 |
| **$v = 0,30\text{ m/s}$** | Fuzzy (`line_follower_fuzzy.py`) | 0,2996 | **175,14** | 0,9524 |
| **$v = 0,50\text{ m/s}$** | PID (`line_follower_pid.py`) | 0,4978 | **104,00** | **1,6291** |
| **$v = 0,50\text{ m/s}$** | Rede Neural MLP (`line_follower_nn.py`) | 0,4974 | 104,14 | 1,6936 |
| **$v = 0,50\text{ m/s}$** | Fuzzy (`line_follower_fuzzy.py`) | 0,4969 | 104,49 | 1,7020 |
| **$v = 0,55\text{ m/s}$** | Fuzzy (`line_follower_fuzzy.py`) | 0,5425 | 96,00 | **2,2398** |
| **$v = 0,55\text{ m/s}$** | Rede Neural MLP (`line_follower_nn.py`) | 0,5431 | **95,66** | 2,2684 |
| **$v = 0,55\text{ m/s}$** | PID (`line_follower_pid.py`) | 0,5431 | 96,04 | 2,3188 |

### Fase 2 — Artigo IEEE (Controle Duplo: Angular $\omega$ + Linear $v \in [0,10;\; 0,62]\text{ m/s}$)

| Controlador | Script | Vel. Média (m/s) | Tempo de Volta (s) | RMSE | Destaque |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Dual Fuzzy** | `line_follower_multi_fuzzy.py` | **0,5700** | **89,11** | 1,8689 | **Menor tempo de volta e maior velocidade média** |
| **PD + P Linear (Multi-PID)** | `line_follower_multi_pid.py` | 0,5611 | 90,79 | 1,8005 | Melhor equilíbrio entre simplicidade e desempenho |
| **MLP Dual-Output (NN)** | `line_follower_multi_nn.py` | 0,5504 | 92,61 | **1,7038** | **Maior precisão de rastreamento (menor RMSE)** |

---

## Estrutura do Repositório

```text
SeguidorDeLinhaROS/
├── config/
│   └── controllers.yaml                 # Ganhos PID das juntas de velocidade das rodas (ros_control)
├── docs/
│   ├── TCC_Jourdan_Pereira_UFMG_2025.pdf
│   └── Control_and_Simulation_of_a_Line_Follower_Robot_IEEE_2026.pdf
├── Graficos/
│   ├── analyze_line_follower.py         # Pós-processamento e gráficos (erro, saída angular e sensores)
│   └── analyze_line_followerVW.py       # Pós-processamento completo (erro, angular, linear e heatmap)
├── launch/
│   ├── gazebo.launch                    # Sobe Gazebo + pista + robô + sensor_processor + controladores
│   └── display.launch                   # Visualização do modelo URDF no RViz
├── meshes/                              # Malhas 3D STL do chassi Pisca e das rodas
├── models/pista_model/                  # Modelo SDF e texturas da pista oficial de testes
├── rl/                                  # Frente experimental: ambiente Gymnasium + Behavior Cloning + PPO
├── scripts/
│   ├── sensor_processor.py              # Converte as 13 câmeras em vetor binário /line_sensors
│   ├── simple_wheel_controller.py       # Converte /cmd_vel (Twist) em velocidade angular de cada roda
│   ├── line_follower_pid.py             # [TCC] PID com velocidade linear fixa
│   ├── line_follower_fuzzy.py           # [TCC] Fuzzy SISO com velocidade linear fixa
│   ├── line_follower_nn.py              # [TCC] Rede Neural MLP (1 saída: angular_z)
│   ├── line_follower_multi_pid.py       # [Artigo] PD angular + controle proporcional linear
│   ├── line_follower_multi_fuzzy.py     # [Artigo] Dual Fuzzy (angular + linear desacoplados)
│   ├── line_follower_multi_nn.py        # [Artigo] MLP Dual-Output (2 saídas: angular_z e linear_x)
│   ├── ppo_controller.py                # [Experimental] Controlador RL via Stable-Baselines3 PPO
│   └── mlp_line_follower*.joblib        # Pesos pré-treinados das redes neurais MLP
├── Treinamento/
│   ├── train_mlp_va.py                  # Treinamento supervisionado da MLP de 1 saída (TCC)
│   └── train_mlp_vavl.py                # Treinamento supervisionado da MLP de 2 saídas (Artigo)
├── urdf/
│   └── robo.urdf                        # Modelo URDF/Xacro do robô Pisca + 13 sensores + plugins Gazebo
├── Vai pro TCC/                         # Gráficos consolidados e logs de resultados dos experimentos
└── worlds/
    ├── pista.world                      # Mundo principal com circuito completo de competição
    └── teste.world                      # Circuito retangular de validação inicial
```

---

## Como Instalar e Executar

O projeto requer **Ubuntu 20.04 LTS** com **ROS 1 Noetic** e **Gazebo 11** *(funciona nativamente no Linux ou no **Windows 11 via WSL 2 com `Ubuntu-20.04` + WSLg**)*.

### 1. Instalar dependências do ROS Noetic e Python

```bash
sudo apt update
sudo apt install -y \
  ros-noetic-desktop-full \
  ros-noetic-ros-control \
  ros-noetic-ros-controllers \
  ros-noetic-gazebo-ros-control \
  ros-noetic-joint-state-publisher-gui \
  ros-noetic-teleop-twist-keyboard \
  python3-pip

pip3 install numpy scipy networkx scikit-fuzzy "scikit-learn==1.3.2" joblib pandas matplotlib seaborn opencv-python
```
*(Recomenda-se `scikit-learn==1.3.2` para carregar diretamente os modelos `.joblib` pré-treinados em `scripts/`, ou reexecute os scripts em `Treinamento/` caso utilize outra versão).*

### 2. Clonar e compilar no workspace Catkin

```bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws/src
git clone https://github.com/JourdanHen/SeguidorDeLinhaROS.git robo_seguidor_linha
chmod +x ~/catkin_ws/src/robo_seguidor_linha/scripts/*.py

cd ~/catkin_ws
catkin_make
source ~/catkin_ws/devel/setup.bash
```

### 3. Executar a simulação (3 terminais)

**Terminal 1 — Simulador Gazebo + Processador dos 13 Sensores:**
```bash
source ~/catkin_ws/devel/setup.bash
roslaunch robo_seguidor_linha gazebo.launch
```

**Terminal 2 — Conversor Cinemático das Rodas (`/cmd_vel` → rodas):**
```bash
source ~/catkin_ws/devel/setup.bash
rosrun robo_seguidor_linha simple_wheel_controller.py
```

**Terminal 3 — Escolha um dos Controladores:**
```bash
source ~/catkin_ws/devel/setup.bash

# Controladores do Artigo IEEE (Angular + Linear adaptativa até 0.62 m/s):
rosrun robo_seguidor_linha line_follower_multi_fuzzy.py
# ou: rosrun robo_seguidor_linha line_follower_multi_pid.py
# ou: rosrun robo_seguidor_linha line_follower_multi_nn.py

# Controladores do TCC (Apenas Angular, velocidade linear fixa em 0.50 m/s):
# rosrun robo_seguidor_linha line_follower_pid.py
# rosrun robo_seguidor_linha line_follower_fuzzy.py
# rosrun robo_seguidor_linha line_follower_nn.py
```

Com o terminal do controlador em foco:
* Pressione **`s`** para **iniciar / pausar** o robô e a gravação dos dados da volta.
* Pressione **`q`** para **encerrar**, calcular o **RMSE** da volta e exportar automaticamente o log `.csv`.

### 4. Gerar gráficos de análise de desempenho

```bash
python3 Graficos/analyze_line_followerVW.py
```
Informe o caminho ou padrão do arquivo `.csv` gerado para visualizar as curvas de erro recalculado, velocidade angular, velocidade linear média e o *heatmap* de ativação dos 13 sensores.

---

## Como Citar

Se este projeto, modelo URDF ou implementação de controladores for útil para sua pesquisa, cite o artigo ou a monografia:

```bibtex
@inproceedings{pereira2026linefollower,
  author    = {Pereira, Jourdan Henrique Martins and Lima, Rog{\'e}rio Rodrigues and Freitas, Gustavo Medeiros},
  title     = {Control and Simulation of a Line-Follower Robot},
  year      = {2026},
  publisher = {IEEE},
  note      = {ISBN 979-8-3195-1715-9}
}

@thesis{pereira2025tcc,
  author      = {Pereira, Jourdan Henrique Martins},
  title       = {Modelagem e Simula{\c{c}}{\~a}o de um Rob{\^o} Seguidor de Linha usando T{\'e}cnicas de Controle PID, L{\'o}gica Fuzzy e Redes Neurais no ROS},
  type        = {Trabalho de Conclus{\~a}o de Curso (Gradua{\c{c}}{\~a}o em Engenharia de Sistemas)},
  institution = {Universidade Federal de Minas Gerais (UFMG)},
  address     = {Belo Horizonte, MG, Brasil},
  year        = {2025}
}
```

---

## Agradecimentos

* Aos professores **Dr. Rogério Rodrigues Lima** e **Dr. Gustavo Medeiros Freitas** (UFMG) pela orientação científica e suporte técnico.
* Ao Eng. Eletricista **João Pedro Rodrigues Trindade** pela disponibilização do robô físico **Pisca** e de sua modelagem CAD.
* À **UFMG**, **CNPq**, **CAPES**, **FAPEMIG** e **Instituto Tecnológico Vale (ITV)**.
