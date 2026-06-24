import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, DataLoader
import pandas as pd
import numpy as np
from pymatgen.core import Structure
from sklearn.metrics import r2_score
from tqdm import tqdm

def build_asymmetric_dataset(csv_path, cif_dir):
    df = pd.read_csv(csv_path)
    numeric_df = df.select_dtypes(include=[np.number])
    feat_cols = [c for c in numeric_df.columns if c != 'optical_bg_eV']
    
    dataset = []
    print(f"Toplam {len(df)} veri asimetrik olarak işleniyor...")

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        formula = row['formula']
        target = row['optical_bg_eV']
        state_feat = torch.tensor(row[feat_cols].values.astype(np.float32), dtype=torch.float32).unsqueeze(0)
        
        cif_path = os.path.join(cif_dir, f"{formula}.cif")
        
        if os.path.exists(cif_path):
            try:
                struct = Structure.from_file(cif_path)
                x = torch.tensor([[site.specie.Z] for site in struct], dtype=torch.float32)
                neighbors = struct.get_all_neighbors(r=5.0)
                edge_index, edge_attr = [], []
                for i, nbs in enumerate(neighbors):
                    for nb in nbs:
                        edge_index.append([i, nb.index])
                        edge_attr.append([nb.nn_distance])
                
                edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
            except:
                x = torch.zeros((1, 1))
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, 1))
        else:
            x = torch.zeros((1, 1))
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 1))

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, 
                    u=state_feat, y=torch.tensor([target], dtype=torch.float32))
        dataset.append(data)
    return dataset

class AsymmetricHybridModel(nn.Module):
    def __init__(self, state_in=132, hidden_dim=128):
        super(AsymmetricHybridModel, self).__init__()
        
        self.conv1 = GCNConv(1, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        self.tabular_net = nn.Sequential(
            nn.Linear(state_in, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, hidden_dim)
        )
        
        self.fc_final = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        g_out = F.relu(self.conv1(x, edge_index))
        g_out = F.relu(self.conv2(g_out, edge_index))
        g_out = global_mean_pool(g_out, batch)
        
        t_out = self.tabular_net(data.u)
        
        combined = torch.cat([g_out, t_out], dim=1)
        return self.fc_final(combined)

# --- 3. EĞİTİM ---
dataset = build_asymmetric_dataset('matbench_features_matminer.csv', 'Master_CIF_Library')
loader = DataLoader(dataset, batch_size=32, shuffle=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = AsymmetricHybridModel(state_in=132).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
criterion = nn.MSELoss()

print(f"\nAsimetrik Hibrit Eğitim {len(dataset)} veri ile başladı...")

for epoch in range(500):
    model.train()
    all_preds, all_targets = [], []
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch).squeeze()
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        all_preds.extend(out.detach().cpu().numpy())
        all_targets.extend(batch.y.cpu().numpy())
    
    if epoch % 1 == 0:
        r2 = r2_score(all_targets, all_preds)
        print(f"Epoch {epoch:03d} | R^2 Skoru: {r2:.4f}")

torch.save(model.state_dict(), "Final_Asymmetric_Kalkojen_Model.pth")