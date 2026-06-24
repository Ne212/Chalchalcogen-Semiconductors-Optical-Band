
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.base import BaseEstimator, RegressorMixin

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    from torch_geometric.nn import GCNConv, global_mean_pool
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as GeoDataLoader
    TORCH_GEO_OK = True
except ImportError:
    TORCH_GEO_OK = False
    print("⚠️  torch_geometric bulunamadı. GNN modelleri atlanacak.")

try:
    from pymatgen.core import Structure
    PYMATGEN_OK = True
except ImportError:
    PYMATGEN_OK = False
    print("⚠️  pymatgen bulunamadı. CIF grafikleri oluşturulamayacak.")

from tqdm import tqdm

plt.rcParams.update({
    'figure.dpi': 300,            
    'font.family': 'sans-serif',  
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.labelsize': 14,         
    'axes.labelweight': 'bold',   
    'axes.linewidth': 1.5,        
    'xtick.labelsize': 12,        
    'ytick.labelsize': 12,        
    'xtick.major.width': 1.5,     
    'ytick.major.width': 1.5,     
    'legend.fontsize': 11,
    'legend.frameon': True,
    'legend.edgecolor': 'black',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.8
})

OUTPUT_ROOT   = "Modellerin Grafikleri"
CSV_PATH      = "matbench_features_matminer.csv"
CIF_DIR       = "Master_CIF_Library"
MODELS_DIR    = "Kaydedilmiş Modeller"
OPTUNA_DIR    = os.path.join(MODELS_DIR, "Optuna_Tuned")
N_BINS        = 6       
TOP_N_FEAT    = 20      
PERM_REPEATS  = 5       

os.makedirs(OUTPUT_ROOT, exist_ok=True)

print("=" * 60)
print("  VERİ YÜKLENIYOR")
print("=" * 60)

df = pd.read_csv(CSV_PATH)
feature_cols = [c for c in df.columns if c not in ['formula', 'optical_bg_eV']]
X_raw = df[feature_cols].values.astype(np.float32)
y_all = df['optical_bg_eV'].values.astype(np.float32)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y_all, test_size=0.2, random_state=42
)

scaler_sk = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
X_test_scaled = scaler_sk.transform(X_test_raw)

scaler_optuna_path = os.path.join(OPTUNA_DIR, 'scaler_optuna.joblib')
if os.path.exists(scaler_optuna_path):
    scaler_opt = joblib.load(scaler_optuna_path)
    X_test_scaled_opt = scaler_opt.transform(X_test_raw)
else:
    scaler_opt = scaler_sk
    X_test_scaled_opt = X_test_scaled

print(f"✓ Veri yüklendi: {X_raw.shape[0]} örnek, {X_raw.shape[1]} özellik")
print(f"✓ Test seti: {X_test_scaled.shape[0]} örnek\n")

ALL_MODEL_METRICS = {}

def plot_actual_vs_predicted(y_true, y_pred, save_dir):
    """1. Tolerance bandı kaldırıldı."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.5, s=25, color='#2E86AB', label='Predictions', zorder=3, edgecolor='white', linewidth=0.5)
    
    lo = min(y_true.min(), y_pred.min()) - 0.2
    hi = max(y_true.max(), y_pred.max()) + 0.2
    ax.plot([lo, hi], [lo, hi], 'r--', lw=2.5, label='Perfect Fit', zorder=4)
    
    r2  = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    textstr = f'$R^2$ = {r2:.3f}\nMAE = {mae:.3f} eV\nRMSE = {rmse:.3f} eV'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props, fontweight='bold')

    ax.set_xlabel('True Optical Band Gap (eV)')
    ax.set_ylabel('Predicted Band Gap (eV)')
    
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '1_Actual_vs_Predicted.tif'), dpi=600, bbox_inches='tight')
    plt.close()

def plot_error_distribution(y_true, y_pred, save_dir):
    """2. Sadece Histogram Bırakıldı."""
    errors = y_pred - y_true
    fig, ax = plt.subplots(figsize=(7, 6))
    
    ax.hist(errors, bins=50, color='#E63946', edgecolor='black', linewidth=0.8, alpha=0.8)
    ax.axvline(0, color='black', ls='--', lw=2.5, label='Zero Error')
    ax.axvline(errors.mean(), color='navy', ls='-', lw=2.5, label=f'Mean = {errors.mean():.3f} eV')
    
    from scipy.stats import norm
    mu, std = norm.fit(errors)
    xline = np.linspace(errors.min(), errors.max(), 300)
    ax.plot(xline, norm.pdf(xline, mu, std) * len(errors) * (errors.max() - errors.min()) / 50,
            'k-', lw=2, label=f'Normal Fit ($\sigma$={std:.3f})')
            
    ax.set_xlabel('Residual (Predicted − True) (eV)')
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '2_Error_Distribution.tif'), dpi=600, bbox_inches='tight')
    plt.close()

def plot_feature_importance(model, feat_names, X_test_s, y_test_vals, save_dir, test_graphs=None, device='cpu'):
    """3. Eksenler Roma Rakamı yapıldı, sözlük txt olarak kaydedildi."""
    if X_test_s is None: return

    importance = None

    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(np.ravel(model.coef_))
    elif isinstance(model, torch.nn.Module):
        class PyTorchRegressorWrapper(BaseEstimator, RegressorMixin):
            def __init__(self, torch_model, is_gnn, tg, dev):
                self.torch_model = torch_model
                self.is_gnn = is_gnn
                self.tg = tg
                self.dev = dev
            def fit(self, X, y=None): return self
            def predict(self, X):
                self.torch_model.eval()
                with torch.no_grad():
                    if not self.is_gnn:
                        u_tensor = torch.tensor(X, dtype=torch.float32).to(self.dev)
                        return self.torch_model(u_tensor).cpu().numpy().flatten()
                    else:
                        from torch_geometric.loader import DataLoader as GeoDataLoader
                        temp_graphs = []
                        for i in range(len(self.tg)):
                            g = self.tg[i].clone()
                            g.u = torch.tensor(X[i:i+1], dtype=torch.float32)
                            temp_graphs.append(g)
                        loader = GeoDataLoader(temp_graphs, batch_size=64, shuffle=False)
                        preds = []
                        for batch in loader:
                            out = self.torch_model(batch.to(self.dev)).squeeze()
                            if out.dim() == 0: out = out.unsqueeze(0)
                            preds.extend(out.cpu().numpy().tolist())
                        return np.array(preds)

        is_gnn = ("Hybrid" in save_dir or "MEGNet" in save_dir)
        wrapped_model = PyTorchRegressorWrapper(model, is_gnn, test_graphs, device)
        
        perm = permutation_importance(wrapped_model, X_test_s, y_test_vals,
                                      scoring='r2', n_repeats=PERM_REPEATS, random_state=42, n_jobs=1)
        importance = perm.importances_mean
    else:
        perm = permutation_importance(model, X_test_s, y_test_vals,
                                      scoring='r2', n_repeats=PERM_REPEATS, random_state=42, n_jobs=-1)
        importance = perm.importances_mean

    if importance is not None:
        top_idx = np.argsort(importance)[::-1][:15]
        top_feat = [feat_names[i] for i in top_idx]
        top_imp = importance[top_idx]

        # ROMA RAKAMLARINA DÖNÜŞTÜRME
        roman_map = {1: 'I', 2: 'II', 3: 'III', 4: 'IV', 5: 'V', 6: 'VI', 7: 'VII', 8: 'VIII', 9: 'IX', 10: 'X',
                     11: 'XI', 12: 'XII', 13: 'XIII', 14: 'XIV', 15: 'XV', 16: 'XVI', 17: 'XVII', 18: 'XVIII', 19: 'XIX', 20: 'XX'}
        
        # En önemli özellik = I olacak şekilde liste oluştur
        roman_labels = [roman_map[i+1] for i in range(len(top_feat))]
        
        # 3.1: TXT DOSYASINA YAZDIR
        txt_path = os.path.join(save_dir, '3_Feature_Mapping.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("Feature Importance Mapping\n")
            f.write("==========================\n")
            for r_num, feat, imp in zip(roman_labels, top_feat, top_imp):
                f.write(f"{r_num:<5} : {feat} (Importance: {imp:.4f})\n")

        # 3.2: GRAFİĞİ ÇİZ
        fig, ax = plt.subplots(figsize=(9, 8))
        
        # Renk paleti yerine tek bir şık akademik mavi (#457B9D) kullanıyoruz
        ax.barh(range(len(top_idx)), top_imp[::-1], color='#457B9D', edgecolor='black', linewidth=1.2, alpha=0.9)
        
        ax.set_yticks(range(len(top_idx)))
        ax.set_yticklabels(roman_labels[::-1], fontsize=12, fontweight='bold')
        ax.set_xlabel('Feature Importance Score', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '3_Feature_Importance.tif'), dpi=600, bbox_inches='tight')
        plt.close()

def plot_confusion_matrix_reg(y_true, y_pred, save_dir):
    """4. Sadece Counts grafiği bırakıldı."""
    percentiles = np.linspace(0, 100, N_BINS + 1)
    bin_edges   = np.percentile(y_true, percentiles)
    bin_edges[0]  -= 0.001
    bin_edges[-1] += 0.001
    bin_labels = [f'{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}' for i in range(N_BINS)]
    
    y_true_b = np.digitize(y_true, bin_edges[1:-1])
    y_pred_b = np.digitize(y_pred, bin_edges[1:-1])
    labels = list(range(N_BINS))
    
    cm = confusion_matrix(y_true_b, y_pred_b, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=bin_labels, yticklabels=bin_labels, 
                ax=ax, linewidths=0.5, linecolor='black', annot_kws={"weight": "bold", "size":12})
    
    ax.set_xlabel('Predicted Band (eV)', fontweight='bold')
    ax.set_ylabel('True Band (eV)', fontweight='bold')
    # ax.set_title('Counts', fontweight='bold', fontsize=14) # İsteğe bağlı başlığı tamamen sildik
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=11, fontweight='bold')
    plt.setp(ax.get_yticklabels(), rotation=0,  fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '4_Confusion_Matrix.tif'), dpi=600, bbox_inches='tight')
    plt.close()

def plot_physical_consistency(y_true, y_pred, save_dir):
    """5. Sadece 'Absolute Error vs True Band Gap' grafiği bırakıldı."""
    errors = y_pred - y_true
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sc = ax.scatter(y_true, np.abs(errors), alpha=0.6, s=30, c=y_true, cmap='plasma', zorder=3, edgecolor='grey', linewidth=0.5)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('True Gap (eV)', weight='bold')
    
    ax.axhline(np.abs(errors).mean(), color='red', ls='--', lw=2.5, label=f'Mean |Error| = {np.abs(errors).mean():.3f} eV')
    
    ax.set_xlabel('True Band Gap (eV)', fontweight='bold')
    ax.set_ylabel('Absolute Error (eV)', fontweight='bold')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '5_Physical_Consistency.tif'), dpi=600, bbox_inches='tight')
    plt.close()

def generate_all_plots(model_name, y_true, y_pred, model_obj, feat_names, X_test_s, y_test_s, save_dir, test_graphs=None, device='cpu'):
    os.makedirs(save_dir, exist_ok=True)
    y_true, y_pred = np.asarray(y_true, dtype=np.float32), np.asarray(y_pred, dtype=np.float32)
    r2, mae = r2_score(y_true, y_pred), mean_absolute_error(y_true, y_pred)
    print(f"   R² = {r2:.4f}  |  MAE = {mae:.4f} eV")
    
    ALL_MODEL_METRICS[model_name] = {'R2': r2, 'MAE': mae}

    plot_actual_vs_predicted(y_true, y_pred, save_dir)
    plot_error_distribution(y_true, y_pred, save_dir)
    plot_feature_importance(model_obj, feat_names, X_test_s, y_test_s, save_dir, test_graphs, device)
    plot_confusion_matrix_reg(y_true, y_pred, save_dir)
    plot_physical_consistency(y_true, y_pred, save_dir)
    print(f"   ✓  Grafikler → {save_dir}/")

def plot_final_comparison(metrics_dict, save_dir):
    if not metrics_dict: return
        
    # ================= R2 GRAFİĞİ =================
    sorted_r2 = sorted(metrics_dict.items(), key=lambda item: item[1]['R2'], reverse=True)
    names_r2_plot = [x[0] for x in sorted_r2][::-1]
    r2_vals_plot = [x[1]['R2'] for x in sorted_r2][::-1]

    fig, ax = plt.subplots(figsize=(12, max(6, len(names_r2_plot) * 0.45)))
    bars1 = ax.barh(names_r2_plot, r2_vals_plot, color='#219ebc', edgecolor='black', linewidth=1.2)
    
    ax.set_xlabel('$R^2$ Score', fontsize=14, fontweight='bold')
    ax.set_xlim(min(r2_vals_plot) - 0.1, 1.05)

    for bar in bars1:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.3f}', 
                 ha='left', va='center', fontsize=11, fontweight='bold')

    

    plt.setp(ax.get_yticklabels(), fontweight='bold', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '00_AllModels_R2_Comparison.tif'), dpi=600, bbox_inches='tight')
    plt.close()

    # ================= MAE GRAFİĞİ =================
    sorted_mae = sorted(metrics_dict.items(), key=lambda item: item[1]['MAE'])
    names_mae_plot = [x[0] for x in sorted_mae][::-1]
    mae_vals_plot = [x[1]['MAE'] for x in sorted_mae][::-1]

    fig, ax = plt.subplots(figsize=(12, max(6, len(names_mae_plot) * 0.45)))
    bars2 = ax.barh(names_mae_plot, mae_vals_plot, color='#fb8500', edgecolor='black', linewidth=1.2)
    
    ax.set_xlabel('MAE (eV)', fontsize=14, fontweight='bold')
    
    for bar in bars2:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height()/2, f'{width:.3f}', 
                 ha='left', va='center', fontsize=11, fontweight='bold')
                 
    

    plt.setp(ax.get_yticklabels(), fontweight='bold', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '00_AllModels_MAE_Comparison.tif'), dpi=600, bbox_inches='tight')
    plt.close()

class ChalcogenideFusionNet(nn.Module):
    def __init__(self, tabular_dim):
        super().__init__()
        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_dim, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU()
        )
        self.final_layers = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x): return self.final_layers(self.tabular_branch(x))

if TORCH_GEO_OK:
    class MEGNetHybrid(nn.Module):
        def __init__(self, node_in=1, state_in=132, hidden_dim=64):
            super().__init__()
            self.conv1 = GCNConv(node_in, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.state_mlp = nn.Sequential(nn.Linear(state_in, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, hidden_dim))
            self.fc_final = nn.Sequential(nn.Linear(hidden_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        def forward(self, data):
            x, ei, batch = data.x, data.edge_index, data.batch
            g = global_mean_pool(F.relu(self.conv2(F.relu(self.conv1(x, ei)), ei)), batch)
            s = self.state_mlp(data.u)
            return self.fc_final(torch.cat([g, s], dim=1))

    class AsymmetricHybridModel(nn.Module):
        def __init__(self, state_in=132, hidden_dim=128):
            super().__init__()
            self.conv1 = GCNConv(1, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.tabular_net = nn.Sequential(nn.Linear(state_in, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, hidden_dim))
            self.fc_final = nn.Sequential(nn.Linear(hidden_dim * 2, 128), nn.ReLU(), nn.Linear(128, 1))
        def forward(self, data):
            x, ei, batch = data.x, data.edge_index, data.batch
            g = global_mean_pool(F.relu(self.conv2(F.relu(self.conv1(x, ei)), ei)), batch)
            t = self.tabular_net(data.u)
            return self.fc_final(torch.cat([g, t], dim=1))

def build_graph_dataset_from_df(df, feat_cols, cif_dir):
    dataset = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="CIF → Graph"):
        formula = row['formula']
        target  = row['optical_bg_eV']
        state_f = torch.tensor(row[feat_cols].values.astype(np.float32), dtype=torch.float32).unsqueeze(0)
        cif_path = os.path.join(cif_dir, f"{formula}.cif")

        if os.path.exists(cif_path) and PYMATGEN_OK:
            try:
                struct = Structure.from_file(cif_path)
                node_x = torch.tensor([[s.specie.Z] for s in struct], dtype=torch.float32)
                nbs_all = struct.get_all_neighbors(r=5.0)
                ei_list, ea_list = [], []
                for i, nbs in enumerate(nbs_all):
                    for nb in nbs:
                        ei_list.append([i, nb.index])
                        ea_list.append([nb.nn_distance])
                if ei_list:
                    ei, ea = torch.tensor(ei_list, dtype=torch.long).t().contiguous(), torch.tensor(ea_list, dtype=torch.float32)
                else:
                    node_x, ei, ea = torch.zeros((1, 1)), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))
            except Exception:
                node_x, ei, ea = torch.zeros((1, 1)), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))
        else:
            node_x, ei, ea = torch.zeros((1, 1)), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))
        dataset.append(Data(x=node_x, edge_index=ei, edge_attr=ea, u=state_f, y=torch.tensor([target], dtype=torch.float32)))
    return dataset

def predict_gnn(model, loader, device):
    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch).squeeze()
            if out.dim() == 0: out = out.unsqueeze(0)
            preds.extend(out.cpu().numpy().tolist())
            trues.extend(batch.y.cpu().numpy().tolist())
    return np.array(trues, dtype=np.float32), np.array(preds, dtype=np.float32)

sklearn_models = {
    'Gradient_Boosting':  ('Gradient_Boosting.joblib',  X_test_scaled),
    'KNN':                ('KNN.joblib',                X_test_scaled),
    'Ridge_Linear':       ('Ridge_Linear.joblib',       X_test_scaled),
    'Lasso_Linear':       ('Lasso_Linear.joblib',       X_test_scaled),
    'ElasticNet':         ('ElasticNet.joblib',         X_test_scaled),
    'Decision_Tree':      ('Decision_Tree.joblib',      X_test_scaled),
}

optuna_models = {
    'XGBoost_Optuna':       ('XGBoost_optuna_best.joblib',      X_test_scaled_opt),
    'SVR_RBF_Optuna':       ('SVR_RBF_optuna_best.joblib',      X_test_scaled_opt),
    'Random_Forest_Optuna': ('Random_Forest_optuna_best.joblib', X_test_scaled_opt),
    'MLP_Optuna':           ('MLP_optuna_best.joblib',          X_test_scaled_opt),
}

print("\n" + "=" * 60)
print("  SKLearn / JOBLIB MODELLERİ")
print("=" * 60)

for model_name, (fname, X_s) in sklearn_models.items():
    path = os.path.join(MODELS_DIR, fname)
    if not os.path.exists(path): continue
    print(f"\n▶  {model_name}")
    model  = joblib.load(path)
    y_pred = model.predict(X_s)
    generate_all_plots(model_name, y_test, y_pred, model, feature_cols, X_s, y_test, os.path.join(OUTPUT_ROOT, model_name))

print("\n" + "=" * 60)
print("  OPTUNA TUNED MODELLERİ")
print("=" * 60)

for model_name, (fname, X_s) in optuna_models.items():
    path = os.path.join(OPTUNA_DIR, fname)
    if not os.path.exists(path): continue
    print(f"\n▶  {model_name}")
    model  = joblib.load(path)
    y_pred = model.predict(X_s)
    generate_all_plots(model_name, y_test, y_pred, model, feature_cols, X_s, y_test, os.path.join(OUTPUT_ROOT, model_name))

print("\n" + "=" * 60)
print("  PYTORCH MODELLERİ")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
input_size = X_raw.shape[1]

fusion_pth = os.path.join(MODELS_DIR, 'Kalkojen_Fusion_Model_V1.pth')
if os.path.exists(fusion_pth):
    print(f"\n▶  Kalkojen_Fusion_Model_V1")
    fusion_model = ChalcogenideFusionNet(tabular_dim=input_size).to(device)
    fusion_model.load_state_dict(torch.load(fusion_pth, map_location=device))
    fusion_model.eval()

    X_test_t = torch.tensor(X_test_raw, dtype=torch.float32).to(device)
    with torch.no_grad():
        fusion_preds = fusion_model(X_test_t).squeeze().cpu().numpy()

    generate_all_plots(
        'Kalkojen_Fusion_Model_V1', y_test, fusion_preds, fusion_model, 
        feature_cols, X_test_scaled, y_test, 
        os.path.join(OUTPUT_ROOT, 'Kalkojen_Fusion_Model_V1'),
        test_graphs=None, device=device
    )

if TORCH_GEO_OK:
    megnet_pth = os.path.join(MODELS_DIR, 'Kalkojen_MEGNet_Hybrid.pth')
    asym_pth   = os.path.join(MODELS_DIR, 'Final_Asymmetric_Kalkojen_Model.pth')
    need_gnn = (os.path.exists(megnet_pth) or os.path.exists(asym_pth))
    cif_ready = os.path.exists(CIF_DIR) and PYMATGEN_OK

    if need_gnn and cif_ready:
        print(f"\n  CIF grafikleri oluşturuluyor (bu işlem uzun sürebilir)...")
        all_idx  = list(range(len(df)))
        _, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42)
        test_df  = df.iloc[test_idx].reset_index(drop=True)
        y_test_gnn = test_df['optical_bg_eV'].values.astype(np.float32)

        test_graphs = build_graph_dataset_from_df(test_df, feature_cols, CIF_DIR)
        test_loader = GeoDataLoader(test_graphs, batch_size=32, shuffle=False)

        if os.path.exists(megnet_pth):
            print(f"\n▶  MEGNet_Hybrid")
            megnet_model = MEGNetHybrid(state_in=input_size).to(device)
            megnet_model.load_state_dict(torch.load(megnet_pth, map_location=device))
            y_true_gnn, megnet_preds = predict_gnn(megnet_model, test_loader, device)

            generate_all_plots(
                'MEGNet_Hybrid', y_true_gnn, megnet_preds, megnet_model, 
                feature_cols, X_test_scaled, y_true_gnn, 
                os.path.join(OUTPUT_ROOT, 'MEGNet_Hybrid'),
                test_graphs=test_graphs, device=device
            )

        if os.path.exists(asym_pth):
            print(f"\n▶  Asymmetric_Hybrid")
            asym_model = AsymmetricHybridModel(state_in=input_size).to(device)
            asym_model.load_state_dict(torch.load(asym_pth, map_location=device))
            y_true_gnn, asym_preds = predict_gnn(asym_model, test_loader, device)

            generate_all_plots(
                'Asymmetric_Hybrid', y_true_gnn, asym_preds, asym_model, 
                feature_cols, X_test_scaled, y_true_gnn, 
                os.path.join(OUTPUT_ROOT, 'Asymmetric_Hybrid'),
                test_graphs=test_graphs, device=device
            )

plot_final_comparison(ALL_MODEL_METRICS, OUTPUT_ROOT)

print("\n" + "=" * 60)
print("  TÜM GRAFİKLER TAMAMLANDI")
print("=" * 60)