import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score

class HybridDataset(Dataset):
    def __init__(self, csv_path, cif_library_path):
        self.df = pd.read_csv(csv_path)
        
        if os.path.exists(cif_library_path):
            self.available_cifs = set(f.replace(".cif", "") for f in os.listdir(cif_library_path))
        else:
            self.available_cifs = set()
            print(f"Uyarı: {cif_library_path} bulunamadı!")

        self.feature_cols = [c for c in self.df.columns if c not in ['formula', 'optical_bg_eV']]
        self.tabular_features = self.df[self.feature_cols].values.astype(np.float32)
        self.targets = self.df['optical_bg_eV'].values.astype(np.float32)
        self.formulas = self.df['formula'].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        tab_feat = torch.tensor(self.tabular_features[idx], dtype=torch.float32)
        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        
        formula = str(self.formulas[idx])
        has_cif = 1 if formula in self.available_cifs else 0
            
        return tab_feat, target, has_cif

class ChalcogenideFusionNet(nn.Module):
    def __init__(self, tabular_dim):
        super(ChalcogenideFusionNet, self).__init__()
        
        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU()
        )
        
        self.final_layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x_tab):
        tab_out = self.tabular_branch(x_tab)
        return self.final_layers(tab_out)

def train_model():
    dataset = HybridDataset('matbench_features_matminer.csv', 'Master_CIF_Library')
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    input_size = dataset.tabular_features.shape[1]
    
    model = ChalcogenideFusionNet(tabular_dim=input_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"Eğitim {input_size} özellik ve {len(dataset)} veri ile başlıyor...")
    
    for epoch in range(300):
        model.train()
        epoch_preds = []
        epoch_targets = []
        total_loss = 0
        
        for batch_x, batch_y, has_cif in loader:
            optimizer.zero_grad()
            preds = model(batch_x).squeeze()
            
            if preds.dim() == 0: preds = preds.unsqueeze(0)
            
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            epoch_preds.extend(preds.detach().cpu().numpy())
            epoch_targets.extend(batch_y.cpu().numpy())
        
        current_r2 = r2_score(epoch_targets, epoch_preds)
        avg_loss = total_loss / len(loader)
        
        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | R^2 Skoru: {current_r2:.4f}")

    torch.save(model.state_dict(), "Kalkojen_Fusion_Model_V1.pth")
    print("\nModel başarıyla eğitildi ve kaydedildi.")

if __name__ == "__main__":
    train_model()