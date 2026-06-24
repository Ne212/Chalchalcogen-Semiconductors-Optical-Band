import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_csv('matbench_features_matminer.csv')

target_col = 'optical_bg_eV'
X = df.drop(columns=['formula', target_col])
y = df[target_col]

model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05, 
    random_state=42,
    objective='reg:squarederror',
    n_jobs=-1
)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

mae_scores = []
rmse_scores = []
r2_scores = []

print(f"Toplam {len(df)} bileşik ile XGBoost eğitiliyor...")
print("5-Fold Cross Validation uygulanıyor...\n")

for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)
    
    print(f"Fold {fold+1} - MAE: {mae:.4f} eV | RMSE: {rmse:.4f} eV | R2: {r2:.4f}")

print("\n=== BÜYÜK VERİ: XGBoost Ortalama Sonuçları ===")
print(f"Ortalama MAE:  {np.mean(mae_scores):.4f} eV (+/- {np.std(mae_scores):.4f})")
print(f"Ortalama RMSE: {np.mean(rmse_scores):.4f} eV")
print(f"Ortalama R2:   {np.mean(r2_scores):.4f}")

model.fit(X, y)
importances = model.feature_importances_
feature_names = X.columns

feature_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_df = feature_df.sort_values(by='Importance', ascending=False).head(10)

print("\n=== En Etkili 10 Magpie Özelliği (1422 Bileşik) ===")
print(feature_df.to_string(index=False))


plt.figure(figsize=(12, 7))
plt.barh(feature_df['Feature'][::-1], feature_df['Importance'][::-1], color='crimson')
plt.xlabel('XGBoost Özellik Önemi (Feature Importance)')
plt.title('Büyük Veri Setinde (1422) Bant Aralığını Belirleyen Özellikler')
plt.tight_layout()
plt.savefig('xgboost_large_data_importance.tif', dpi=600)
print("\nÖzellik önemi grafiği 'xgboost_large_data_importance.tif' olarak kaydedildi.")