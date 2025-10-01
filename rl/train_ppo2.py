#!/usr/bin/env python3
import os
import torch

import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

# Importa o ambiente do seu projeto
from env_line_follower import LineFollowerEnv


# ==========================
# Função auxiliar para carregar pesos do BC
# ==========================
def load_bc_weights_into_ppo(model, bc_path):
    """
    Copia os pesos de um modelo de Behavior Cloning (PyTorch)
    para a rede de política do PPO (Stable-Baselines3).
    """
    if not os.path.exists(bc_path):
        print(f"[WARN] Arquivo {bc_path} não encontrado, iniciando PPO do zero.")
        return model

    print(f"[INFO] Carregando pesos do Behavior Cloning de {bc_path}")
    bc_state = torch.load(bc_path, map_location="cpu")

    # A rede do PPO é acessível via model.policy.mlp_extractor e model.policy.action_net
    ppo_state = model.policy.state_dict()

    # Filtra apenas os pesos que batem
    bc_state_filtered = {k: v for k, v in bc_state.items() if k in ppo_state}

    # Copia
    ppo_state.update(bc_state_filtered)
    model.policy.load_state_dict(ppo_state)

    print(f"[INFO] Pesos carregados no PPO com sucesso.")
    return model


def main():
    # Caminho do arquivo de pré-treino
    bc_model_path = os.path.join(os.path.dirname(__file__), "bc_pretrained.pt")

    # Cria o ambiente
    env = LineFollowerEnv()
    check_env(env, warn=True)

    # Cria PPO
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log="./ppo_tensorboard/"
    )

    # Carrega pesos do BC se existir
    model = load_bc_weights_into_ppo(model, bc_model_path)

    # Treina PPO
    model.learn(total_timesteps=200_000)

    # Salva modelo treinado
    model.save("./ppo_line_follower")
    print("[OK] PPO treinado e salvo em ./ppo_line_follower")


if __name__ == "__main__":
    main()
