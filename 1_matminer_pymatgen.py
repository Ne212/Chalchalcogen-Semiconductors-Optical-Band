import pandas as pd
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty


df = pd.read_csv('chalcogenide_optical_bandgap_matbench.csv')


df_base = df[['formula', 'optical_bg_eV']].copy()

print("1. Aşama: Formüller Pymatgen Composition objelerine dönüştürülüyor...")

comp_featurizer = StrToComposition()
df_comp = comp_featurizer.featurize_dataframe(df_base, col_id="formula")

print("2. Aşama: Magpie özellikleri çıkarılıyor (Bu işlem birkaç saniye sürebilir)...")

ep_featurizer = ElementProperty.from_preset(preset_name="magpie")
df_features = ep_featurizer.featurize_dataframe(df_comp, col_id="composition")


df_final = df_features.drop(columns=['composition'])

print("\n--- Çıkarılan Yeni Özelliklerden Bazıları ---")
print(df_final.columns.tolist()[:10]) # Sadece ilk 10'unu görelim

print(f"\nOrijinal veri seti boyutu: {df_base.shape}")
print(f"Matminer sonrası veri seti boyutu: {df_final.shape}")


df_final.to_csv('matbench_features_matminer.csv', index=False)
print("\nYeni veri seti 'chalcogenide_features_matminer.csv' olarak kaydedildi!")