import os
import time
import pandas as pd
from pymatgen.core import Composition
from mp_api.client import MPRester
from pymatgen.io.cif import CifWriter
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

cif_dir = "CIF_Dosyalari_Nihai" 
if not os.path.exists(cif_dir):
    os.makedirs(cif_dir)

API_KEY = "RYXrZQR8cAMHTZ5C3v50VvZMZPXvm5QI"

df = pd.read_csv('matbench_features_matminer.csv')
formulas = df['formula'].unique()

print(f"Toplam {len(formulas)} formül için NİHAİ SÖMÜRÜ başlatılıyor...")
print("Kurallar:\n1. Formül acımasızca yuvarlanacak.\n2. is_stable filtresi YOK.\n3. Bulunanlar arasından en düşük enerjili olan indirilecek.\n")

def acimasiz_yuvarlama_ve_sadelestirme(formula, dopant_threshold=0.15):
    comp = Composition(formula)
    total_atoms = sum(comp.values())
    
    kalanlar = {el: miktar for el, miktar in comp.items() if (miktar/total_atoms) >= dopant_threshold}
    
    if not kalanlar: return formula 
    
    yeni_toplam = sum(kalanlar.values())
    norm_dict = {el: miktar/yeni_toplam for el, miktar in kalanlar.items()}
    
    en_iyi_hata = 999
    en_iyi_formul = None
    
    import numpy as np
    for katsayi in range(1, 10): 
        deneme_dict = {el: np.round(oran * katsayi) for el, oran in norm_dict.items()}
        if 0 in deneme_dict.values(): continue
        
        hata = sum([abs((oran * katsayi) - deneme_dict[el]) for el, oran in norm_dict.items()])
        if hata < en_iyi_hata:
            en_iyi_hata = hata
            en_iyi_formul = Composition(deneme_dict).reduced_formula
        if hata < 0.1: break
            
    return en_iyi_formul

yuvarlanmis_formuller = {f: acimasiz_yuvarlama_ve_sadelestirme(f) for f in formulas}
unique_yuvarlanmis = list(set(yuvarlanmis_formuller.values()))

print(f"{len(formulas)} karmaşık alaşım, {len(unique_yuvarlanmis)} adet temel kafese (Parent Lattice) indirgendi!\n")

basarili = 0
hata_alanlar = []

with MPRester(API_KEY) as mpr:
    for ana_kafes in tqdm(unique_yuvarlanmis, desc="CIF'ler İndiriliyor"):
        try:
            docs = mpr.materials.summary.search(
                formula=ana_kafes,
                fields=["structure", "material_id", "energy_above_hull"]
            )
            
            if docs:
                best_doc = sorted(docs, key=lambda x: x.energy_above_hull)[0]
                
                cif_path = os.path.join(cif_dir, f"{ana_kafes}_mp-{best_doc.material_id}.cif")
                CifWriter(best_doc.structure).write_file(cif_path)
                basarili += 1
            else:
                hata_alanlar.append(ana_kafes)
                
        except Exception as e:
            time.sleep(1)
            hata_alanlar.append(ana_kafes)

print("\n" + "="*40)
print("NİHAİ SÖMÜRÜ ÖZETİ")
print("="*40)
print(f"Başarıyla İndirilen Temel Kafes Sayısı: {basarili} / {len(unique_yuvarlanmis)}")
if hata_alanlar:
    print(f"\nHiçbir Halde Bulunamayanlar (Fiziksel Anomaliler): {hata_alanlar[:10]}")