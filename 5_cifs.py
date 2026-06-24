import os
import requests
import pandas as pd
from tqdm import tqdm
import time

cif_dir = "CIF_Dosyalari_COD_Deneysel"
if not os.path.exists(cif_dir):
    os.makedirs(cif_dir)

df = pd.read_csv('matbench_features_matminer.csv')
formulas = df['formula'].unique()

print(f"Toplam {len(formulas)} formül için DERİN COD MADENCİLİĞİ başlıyor...")
print("Strateji: SQL sorgusu ile deneysel stokiyometri eşleşmesi.\n")

basarili = 0
bulunamayanlar = []

def search_cod_sql(formula):
    base_url = "http://www.crystallography.net/cod/result.php"
    api_url = f"http://www.crystallography.net/cod/api/search/formula/{formula}"
    try:
        response = requests.get(api_url, timeout=10)
        if response.status_code == 200:
            return response.text.splitlines() # Gelen ID listesi
    except:
        return []
    return []

for formula in tqdm(formulas, desc="COD Kazılıyor"):
    try:
        ids = search_cod_sql(formula)
        
        if not ids or len(ids) == 0:
            from pymatgen.core import Composition
            reduced = Composition(formula).reduced_formula
            ids = search_cod_sql(reduced)
            
        if ids:
            best_id = ids[0].strip()
            
            download_url = f"http://www.crystallography.net/cod/{best_id}.cif"
            cif_data = requests.get(download_url, timeout=15)
            
            if cif_data.status_code == 200 and "data_" in cif_data.text:
                file_path = os.path.join(cif_dir, f"{formula}_COD_{best_id}.cif")
                with open(file_path, "w") as f:
                    f.write(cif_data.text)
                basarili += 1
            else:
                bulunamayanlar.append(formula)
        else:
            bulunamayanlar.append(formula)
            
    except Exception as e:
        time.sleep(0.5)
        bulunamayanlar.append(formula)

print("\n" + "="*40)
print("COD MADENCİLİĞİ TAMAMLANDI")
print("="*40)
print(f"Başarıyla İndirilen Gerçek CIF: {basarili}")
print(f"Eksik Kalan (Deneysel Kaydı Yok): {len(bulunamayanlar)}")
print("="*40)