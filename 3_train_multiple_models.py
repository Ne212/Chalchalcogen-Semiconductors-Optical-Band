import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor

save_dir = "Kaydedilmiş Modeller"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"'{save_dir}' klasörü oluşturuldu.\n")

df = pd.read_csv('matbench_features_matminer.csv')
X = df.drop(columns=['formula', 'optical_bg_eV'])
y = df['optical_bg_eV']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(save_dir, 'scaler.joblib'))

models = {
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42, n_jobs=-1),
    "Random_Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient_Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "SVR_RBF": SVR(kernel='rbf', C=10, gamma='scale'),
    "KNN": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
    "Ridge_Linear": Ridge(alpha=1.0),
    "Lasso_Linear": Lasso(alpha=0.01),
    "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5),
    "Decision_Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Neural_Network_MLP": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
}

results = []

print("=== 10 FARKLI YAPAY ZEKA MODELİ EĞİTİLİYOR ===\n")

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results.append({'Model Adı': name, 'R2 Skoru': r2, 'MAE (eV)': mae})
    
    file_path = os.path.join(save_dir, f"{name}.joblib")
    joblib.dump(model, file_path)
    print(f"[{name}] eğitildi ve kaydedildi. (R2: {r2:.4f})")

results_df = pd.DataFrame(results).sort_values(by='R2 Skoru', ascending=False).reset_index(drop=True)

print("\n=== LİDERLİK TABLOSU (TEST VERİSİ SONUÇLARI) ===")
print(results_df.to_string())
print(f"\nTüm modeller ve Scaler '{save_dir}' klasörüne başarıyla kaydedildi!")