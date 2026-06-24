import os
import torch
import torch.nn as nn
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import MetaLayer
import pandas as pd
import numpy as np
from pymatgen.core import Structure
from sklearn.metrics import r2_score

class EdgeModel(nn.Module):
    def __init__(self, node_in, edge_in, state_in, edge_out):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_in * 2 + edge_in + state_in, edge_out),
            nn.ReLU(),
            nn.Linear(edge_out, edge_out)
        )
    def forward(self, src, dest, edge_attr, u, batch):
        out = torch.cat([src, dest, edge_attr, u[batch]], 1)
        return self.edge_mlp(out)

class NodeModel(nn.Module):
    def __init__(self, node_in, edge_in, state_in, node_out):
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(node_in + edge_in + state_in, node_out),
            nn.ReLU(),
            nn.Linear(node_out, node_out)
        )
    def forward(self, x, edge_index, edge_attr, u, batch):
        from torch_scatter import scatter_mean
        row, col = edge_index
        edge_mean = scatter_mean(edge_attr, col, dim=0, dim_size=x.size(0))
        out = torch.cat([x, edge_mean, u[batch]], 1)
        return self.node_mlp(out)

def build_graphs(csv_path, cif_dir):
    df = pd.read_csv(csv_path)
    graphs = []
    
    numeric_df = df.select_dtypes(include=[np.number])
    
    if 'optical_bg_eV' in numeric_df.columns:
        feat_cols = [c for c in numeric_df.columns if c != 'optical_bg_eV']
    else:
        feat_cols = numeric_df.columns.tolist()
    
    print(f"Global State için {len(feat_cols)} sayısal özellik seçildi.")

    for idx, row in df.iterrows():
        formula = row['formula']
        target = row['optical_bg_eV']
        
        state_data = row[feat_cols].values.astype(np.float32)
        state_feat = torch.tensor(state_data, dtype=torch.float32).unsqueeze(0)
        
        cif_path = os.path.join(cif_dir, f"{formula}.cif")
        
        if os.path.exists(cif_path):
            try:
                struct = Structure.from_file(cif_path)
                x = torch.tensor([[site.specie.Z] for site in struct], dtype=torch.float32)
                
                all_neighbors = struct.get_all_neighbors(r=5.0)
                edge_index = []
                edge_attr = []
                for i, neighbors in enumerate(all_neighbors):
                    for nb in neighbors:
                        edge_index.append([i, nb.index])
                        edge_attr.append([nb.nn_distance])
                
                if not edge_index:
                    continue
                    
                edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
                
                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, 
                            u=state_feat, y=torch.tensor([target], dtype=torch.float32))
                graphs.append(data)
            except Exception as e:
                continue
                
    return graphs

print("Grafikler oluşturuluyor (Bu biraz zaman alabilir)...")
dataset = build_graphs('matbench_features_matminer.csv', 'Master_CIF_Library')
loader = DataLoader(dataset, batch_size=32, shuffle=True)

print(f"Toplam {len(dataset)} adet kristal grafiği hazır!")


import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

class MEGNetHybrid(nn.Module):
    def __init__(self, node_in=1, edge_in=1, state_in=132, hidden_dim=64):
        super(MEGNetHybrid, self).__init__()
        
        self.conv1 = GCNConv(node_in, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        self.state_mlp = nn.Sequential(
            nn.Linear(state_in, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, hidden_dim)
        )
        
        self.fc_final = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        g_out = F.relu(self.conv1(x, edge_index))
        g_out = F.relu(self.conv2(g_out, edge_index))
        g_out = global_mean_pool(g_out, batch)
        
        s_out = self.state_mlp(data.u)
        
        combined = torch.cat([g_out, s_out], dim=1)
        return self.fc_final(combined)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MEGNetHybrid(state_in=132).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
criterion = nn.MSELoss()

print(f"Hibrit MEGNet Eğitimi {device} üzerinde başlıyor...")

for epoch in range(1000):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        out = model(batch).squeeze()
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        all_preds.extend(out.detach().cpu().numpy())
        all_targets.extend(batch.y.cpu().numpy())
    
    epoch_r2 = r2_score(all_targets, all_preds)
    if epoch % 1 == 0:
        print(f"Epoch {epoch:03d} | Loss: {total_loss/len(loader):.4f} | R^2: {epoch_r2:.4f}")

torch.save(model.state_dict(), "Kalkojen_MEGNet_Hybrid.pth")
print("\nFinal Hibrit Model Kaydedildi!")