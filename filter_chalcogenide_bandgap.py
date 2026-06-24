"""
Matbench Experimental Band Gap — Chalcogenide Filtresi
=======================================================
Kaynak  : matbench_expt_gap (Zhuo et al. 2018, NPJ Computational Materials)
Lisans  : CC BY 4.0
Atıf    : Zhuo et al. "Predicting the Band Gaps of Inorganic Solids by Machine
          Learning." J. Phys. Chem. Lett. 2018, 9, 1668–1673.
          https://doi.org/10.1021/acs.jpclett.8b00124

"""

import pandas as pd
from matminer.datasets import load_dataset
from pymatgen.core import Composition


print("matbench_expt_gap indiriliyor (~4700 bileşik)...")
df = load_dataset("matbench_expt_gap")
df["composition"] = df["composition"].apply(Composition)

print(f"  Toplam kayıt: {len(df)}")


CHALCOGENS = {"S", "Se", "Te"}

def is_chalcogenide(comp: Composition) -> bool:
    """
    Kalkojen tabanlı yarıiletken kriteri:
      - S, Se veya Te içermeli
      - Sadece oksit olmamalı (O varsa chalcogen de olmalı)
      - Metalik halojenürler hariç: F, Cl, Br, I baskın olmamalı
    """
    el_syms = set(str(e) for e in comp.elements)
    
    
    if not el_syms.intersection(CHALCOGENS):
        return False
    
    
    halogens = {"F", "Cl", "Br", "I"}
    halogen_frac = sum(comp.get_atomic_fraction(e)
                       for e in comp.elements if str(e) in halogens)
    if halogen_frac > 0.5:
        return False
    
    return True

def get_chalcogen(comp: Composition) -> str:
    """Birincil kalkojen elementini döndür (en yüksek mol kesri)"""
    ch_fracs = {str(e): comp.get_atomic_fraction(e)
                for e in comp.elements if str(e) in CHALCOGENS}
    if not ch_fracs:
        return ""
    return max(ch_fracs, key=ch_fracs.get)

def get_family(comp: Composition) -> str:
    """Basit aile sınıflandırması"""
    el_syms = set(str(e) for e in comp.elements)
    n_el    = len(el_syms)
    ch      = el_syms.intersection(CHALCOGENS)

    
    tmd_metals = {"Mo","W","Re","Ti","Zr","Hf","Nb","Ta","V",
                  "Pd","Pt","Cr","Mn","Co","Ni","Fe","Cu","Rh","Ir"}
    if n_el == 2 and el_syms.intersection(tmd_metals) and len(ch)==1:
        return "TMD"
    
    if n_el == 2:
        return "Binary"
    elif n_el == 3:
        return "Ternary"
    elif n_el == 4:
        return "Quaternary"
    else:
        return f"{n_el}-component"


print("Kalkojenidler filtreleniyor...")
mask = df["composition"].apply(is_chalcogenide)
df_ch = df[mask].copy()
print(f"  Kalkojenid kayıt sayısı: {len(df_ch)}")


print("Özellikler hesaplanıyor...")

df_ch["formula"]          = df_ch["composition"].apply(lambda c: c.reduced_formula)
df_ch["chalcogen"]        = df_ch["composition"].apply(get_chalcogen)
df_ch["family"]           = df_ch["composition"].apply(get_family)
df_ch["n_elements"]       = df_ch["composition"].apply(lambda c: len(c.elements))
df_ch["chalcogen_fraction"] = df_ch["composition"].apply(
    lambda c: sum(c.get_atomic_fraction(e)
                  for e in c.elements if str(e) in CHALCOGENS)
)
df_ch["avg_electronegativity"] = df_ch["composition"].apply(
    lambda c: c.average_electroneg
)
df_ch["avg_atomic_mass"] = df_ch["composition"].apply(
    lambda c: float(c.weight) / sum(c.values())
)


def en_std(comp):
    import statistics
    ens = [el.X for el in comp.elements if el.X]
    return round(statistics.stdev(ens), 4) if len(ens) > 1 else 0.0

df_ch["electronegativity_std"] = df_ch["composition"].apply(en_std)



df_ch = df_ch[df_ch["gap expt"] > 0].copy()
print(f"  gap > 0 filtresi sonrası: {len(df_ch)}")


output_cols = [
    "formula",
    "family",
    "chalcogen",
    "n_elements",
    "chalcogen_fraction",
    "avg_electronegativity",
    "electronegativity_std",
    "avg_atomic_mass",
    "gap expt",          
]

df_out = df_ch[output_cols].copy()
df_out = df_out.rename(columns={"gap expt": "optical_bg_eV"})
df_out = df_out.sort_values("optical_bg_eV").reset_index(drop=True)

outpath = "chalcogenide_optical_bandgap_matbench.csv"
df_out.to_csv(outpath, index=False, float_format="%.4f")


print(f"\n✓ Kaydedildi: {outpath}")
print(f"  Toplam kalkojenid: {len(df_out)}")
print(f"  Bant aralığı aralığı: {df_out['optical_bg_eV'].min():.2f} – {df_out['optical_bg_eV'].max():.2f} eV")
print(f"  Ortalama: {df_out['optical_bg_eV'].mean():.2f} eV")
print(f"\n  Aile dağılımı:")
print(df_out["family"].value_counts().to_string())
print(f"\n  Kalkojen dağılımı:")
print(df_out["chalcogen"].value_counts().to_string())
print(f"\n  İlk 5 satır:")
print(df_out.head().to_string())


print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
KAYNAK / ATIF
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Zhuo, Y. et al. "Predicting the Band Gaps of Inorganic Solids
by Machine Learning." J. Phys. Chem. Lett. 2018, 9, 1668–1673.
DOI: 10.1021/acs.jpclett.8b00124

Lisans: CC BY 4.0
Kaynak: matbench_expt_gap (matminer / Materials Project)
Bu dataset deneysel ölçümlerden elde edilmiş GERÇEK bant
aralığı değerleri içerir. Optik absorpsiyon ölçümlerine
dayanmakla birlikte, orijinal makalede ölçüm yöntemi
(Tauc/absorpsiyon/PL) tek tek belirtilmemiştir.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")