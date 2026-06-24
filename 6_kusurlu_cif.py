import os
import pandas as pd
from mp_api.client import MPRester
from pymatgen.io.cif import CifWriter
from tqdm import tqdm

cif_dir = "CIF_Dosyalari"
if not os.path.exists(cif_dir):
    os.makedirs(cif_dir)

df = pd.read_csv('matbench_features_matminer.csv')
formulas = df['formula'].unique()

print(f"Toplam {len(formulas)} farklı formül için Materials Project aranıyor...\n")

API_KEY = "RYXrZQR8cAMHTZ5C3v50VvZMZPXvm5QI"

basarili_cif = 0
hatali_formuller = []

with MPRester(API_KEY) as mpr:
    for formula in tqdm(formulas, desc="CIF İndiriliyor"):
        try:
            docs = mpr.materials.summary.search(
                formula=formula,
                is_stable=True,
                fields=["structure", "material_id"]
            )
            
            if docs:
                structure = docs[0].structure
                mat_id = docs[0].material_id
                
                cif_path = os.path.join(cif_dir, f"{formula}_{mat_id}.cif")
                CifWriter(structure).write_file(cif_path)
                basarili_cif += 1
            else:
                hatali_formuller.append(formula)
                
        except Exception as e:
            hatali_formuller.append(formula)

print("\n=== İNDİRME ÖZETİ ===")
print(f"Başarıyla İndirilen CIF Sayısı: {basarili_cif}")
print(f"Bulunamayan/Hata Alınan Sayı: {len(hatali_formuller)}")
if hatali_formuller:
    print(f"Örnek Bulunamayanlar: {hatali_formuller[:5]}...")