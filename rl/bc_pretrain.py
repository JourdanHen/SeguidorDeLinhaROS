#!/usr/bin/env python3
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

# ==============================
# 1) Dataset personalizado
# ==============================
class LineFollowerDataset(Dataset):
    def __init__(self, csv_files):
        self.data = []
        for f in csv_files:
            df = pd.read_csv(f)
            # Seleciona entradas (13 sensores + erro)
            X = df[[f"sensor_{i}" for i in range(13)] + ["error"]].values.astype(np.float32)
            # Saídas (angular_z e linear_x)
            y = df[["angular_z_output", "linear_x_output"]].values.astype(np.float32)
            self.data.append((X, y))
        # Concatena todos os CSVs
        self.X = np.vstack([d[0] for d in self.data])
        self.y = np.vstack([d[1] for d in self.data])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==============================
# 2) Modelo MLP (similar à política PPO)
# ==============================
class BCPolicy(nn.Module):
    def __init__(self, input_dim=14, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# ==============================
# 3) Treinamento
# ==============================
def train_bc(data_dir, save_path, epochs=20, batch_size=64, lr=1e-3):
    # Carrega todos os CSVs
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    dataset = LineFollowerDataset(csv_files)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Modelo + otimizador
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BCPolicy().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # Loop de treinamento
    for epoch in range(epochs):
        total_loss = 0.0
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(dataloader):.6f}")

    # Salva os pesos
    torch.save(model.state_dict(), save_path)
    print(f"[OK] Modelo salvo em {save_path}")

if __name__ == "__main__":
    data_dir = "./data"
    save_path = "./bc_pretrained.pt"
    train_bc(data_dir, save_path)
