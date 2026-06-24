import os
import pandas as pd
import numpy as np
import joblib
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor

save_dir = "Kaydedilmiş Modeller/Optuna_Tuned"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"'{save_dir}' klasörü oluşturuldu.")

print("Veri yükleniyor ve ölçeklendiriliyor...")
df = pd.read_csv('matbench_features_matminer.csv')
X = df.drop(columns=['formula', 'optical_bg_eV'])
y = df['optical_bg_eV']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, os.path.join(save_dir, 'scaler_optuna.joblib'))

kf = KFold(n_splits=5, shuffle=True, random_state=42)

def objective_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000, step=100),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'random_state': 42,
        'n_jobs': -1
    }
    model = XGBRegressor(**params)
    score = cross_val_score(model, X_scaled, y, cv=kf, scoring='r2', n_jobs=-1).mean()
    return score

def objective_svr(trial):
    params = {
        'C': trial.suggest_float('C', 0.1, 500, log=True),
        'gamma': trial.suggest_categorical('gamma', ['scale', 'auto', 0.1, 0.01, 0.001]),
        'epsilon': trial.suggest_float('epsilon', 0.001, 0.2),
        'kernel': 'rbf'
    }
    model = SVR(**params)
    score = cross_val_score(model, X_scaled, y, cv=kf, scoring='r2', n_jobs=-1).mean()
    return score

def objective_rf(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 800, step=100),
        'max_depth': trial.suggest_categorical('max_depth', [None, 10, 20, 30, 40]),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
        'random_state': 42,
        'n_jobs': -1
    }
    model = RandomForestRegressor(**params)
    score = cross_val_score(model, X_scaled, y, cv=kf, scoring='r2', n_jobs=-1).mean()
    return score

def objective_et(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 800, step=100),
        'max_depth': trial.suggest_categorical('max_depth', [None, 10, 20, 30, 40]),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
        'random_state': 42,
        'n_jobs': -1
    }
    model = ExtraTreesRegressor(**params)
    score = cross_val_score(model, X_scaled, y, cv=kf, scoring='r2', n_jobs=-1).mean()
    return score

def objective_mlp(trial):
    n_layers = trial.suggest_int('n_layers', 1, 3)
    layers = []
    for i in range(n_layers):
        layers.append(trial.suggest_int(f'n_units_l{i}', 32, 256, step=32))
        
    params = {
        'hidden_layer_sizes': tuple(layers),
        'alpha': trial.suggest_float('alpha', 1e-5, 1e-1, log=True),
        'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
        'max_iter': 1000,
        'early_stopping': trial.suggest_categorical('early_stopping', [True, False]),
        'random_state': 42
    }
    model = MLPRegressor(**params)
    score = cross_val_score(model, X_scaled, y, cv=kf, scoring='r2', n_jobs=-1).mean()
    return score

def optimize_and_save(model_name, objective_func, n_trials=30):
    print(f"\n[{model_name}] Optuna Optimizasyonu Başlıyor ({n_trials} Deneme)...")
    
    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    optuna.logging.set_verbosity(optuna.logging.WARNING) 
    
    study.optimize(objective_func, n_trials=n_trials, show_progress_bar=True)
    
    print(f"{model_name} En İyi R2 Skoru (5-Fold CV): {study.best_value:.4f}")
    print(f"{model_name} En İyi Parametreler: {study.best_params}")
    
    best_params = study.best_params
    
    if model_name == 'XGBoost':
        final_model = XGBRegressor(**best_params, random_state=42, n_jobs=-1)
    elif model_name == 'SVR_RBF':
        final_model = SVR(**best_params, kernel='rbf')
    elif model_name == 'Random_Forest':
        final_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
    elif model_name == 'Extra_Trees':
        final_model = ExtraTreesRegressor(**best_params, random_state=42, n_jobs=-1)
    elif model_name == 'MLP':
        layers = tuple([best_params[f'n_units_l{i}'] for i in range(sum('n_units' in k for k in best_params.keys()))])
        filtered_params = {k:v for k,v in best_params.items() if 'n_units' not in k and 'n_layers' not in k}
        final_model = MLPRegressor(hidden_layer_sizes=layers, **filtered_params, max_iter=1500, random_state=42)
        
    final_model.fit(X_scaled, y)
    filepath = os.path.join(save_dir, f"{model_name}_optuna_best.joblib")
    joblib.dump(final_model, filepath)
    print(f"-> {filepath} başarıyla kaydedildi.")
    
    return {'Model': model_name, 'Best_R2': study.best_value}

if __name__ == "__main__":
    N_TRIALS = 100
    
    results = []
    results.append(optimize_and_save('XGBoost', objective_xgb, n_trials=N_TRIALS))
    results.append(optimize_and_save('SVR_RBF', objective_svr, n_trials=N_TRIALS))
    results.append(optimize_and_save('Random_Forest', objective_rf, n_trials=N_TRIALS))
    results.append(optimize_and_save('Extra_Trees', objective_et, n_trials=N_TRIALS))
    results.append(optimize_and_save('MLP', objective_mlp, n_trials=N_TRIALS))
    
    print("\n" + "="*50)
    print("OPTUNA ŞAMPİYONLAR LİGİ SONUÇLARI (5-FOLD CV R2)")
    print("="*50)
    results_df = pd.DataFrame(results).sort_values(by='Best_R2', ascending=False).reset_index(drop=True)
    print(results_df.to_string())
    print("="*50)
    print("\nTüm optimize edilmiş modeller kullanıma hazır!")