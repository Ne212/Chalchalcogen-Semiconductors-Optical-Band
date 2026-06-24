import os
import shutil
import pandas as pd

klasorler = [
    "CIF_Dosyalari_Nihai",
    "CIF_Dosyalari",
    "CIF_Dosyalari_Yuvarlanmis"
]

master_dir = "Master_CIF_Library"
if not os.path.exists(master_dir):
    os.makedirs(master_dir)

df = pd.read_csv('matbench_features_matminer.csv')
hedef_formuller = df['formula'].unique()

print(f"=== MASTER CIF KÜTÜPHANESİ OLUŞTURULUYOR ===")
print(f"Hedef: {len(hedef_formuller)} benzersiz formül için en iyi iskeleti bulmak.\n")

bulunan_sayisi = 0
eslesme_tablosu = []

for formula in hedef_formuller:
    found = False
    for klasor in klasorler:
        if not os.path.exists(klasor):
            continue
            
        cif_listesi = [f for f in os.listdir(klasor) if f.endswith('.cif')]
        
        for dosya in cif_listesi:
            if dosya.startswith(formula + "_") or dosya == (formula + ".cif"):
                kaynak_yol = os.path.join(klasor, dosya)
                hedef_yol = os.path.join(master_dir, f"{formula}.cif")
                
                shutil.copy(kaynak_yol, hedef_yol)
                eslesme_tablosu.append({"formula": formula, "source": klasor, "file": dosya})
                found = True
                bulunan_sayisi += 1
                break
        
        if found:
            break

print(f"İşlem Tamamlandı!")
print(f"Toplam Eşleşen/Kopyalanan CIF: {bulunan_sayisi} / {len(hedef_formuller)}")
print(f"Master Klasör: {os.path.abspath(master_dir)}")

eksikler = len(hedef_formuller) - bulunan_sayisi
if eksikler > 0:
    print(f"⚠️ {eksikler} formül için hala 3D yapı bulunamadı. MEGNet bu verilerde GNN lobunu pas geçecek.")

# İstatistikleri CSV olarak kaydet (opsiyonel)
pd.DataFrame(eslesme_tablosu).to_csv("master_cif_mapping.csv", index=False)