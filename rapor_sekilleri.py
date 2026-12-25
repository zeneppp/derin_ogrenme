"""Rapordaki şekilleri kayıtlı sonuç dosyalarından çizer -> rapor_sekilleri/

Model eğitmez ve test kümesini yeniden ölçmez. Defter 1-4 çalıştırıldıktan sonra kullanılır.
Çalıştırma: python rapor_sekilleri.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#666666"
KLASOR = Path("rapor_sekilleri")
KLASOR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})


def oku(ad):
    return json.loads(Path(ad).read_text(encoding="utf-8"))


def kaydet(fig, ad):
    for eksen in fig.axes:   # ondalık ayırıcı virgül olsun
        if eksen.get_ylabel():
            eksen.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    fig.tight_layout()
    fig.savefig(KLASOR / ad, dpi=200, facecolor="white")
    plt.close(fig)


# Şekil 1: örnek veri (yalnızca eğitim kümesi, Model A'nın en çok dayandığı 6 özellik)
veri = pd.read_csv("eCommerce-dataset.csv")
bolme, on_isleme = oku("hazir_veri/splits.json"), oku("hazir_veri/on_isleme.json")
egitim = veri.iloc[bolme["egitim"]]
basliklar = {"Customer_Service_Calls": "Destek araması (adet)", "Lifetime_Value": "Müşteri değeri (Lifetime_Value)",
             "Cart_Abandonment_Rate": "Sepet terk oranı (%)", "Age": "Yaş",
             "Days_Since_Last_Purchase": "Son alışverişten geçen gün", "Email_Open_Rate": "E-posta açma oranı (%)"}
fig, eksenler = plt.subplots(2, 3, figsize=(8, 3.9))
for eksen, (sutun, baslik) in zip(eksenler.flat, basliklar.items()):
    alt, ust = on_isleme["sinirlar"][sutun]
    s = egitim[sutun].where((egitim[sutun] >= alt) & (egitim[sutun] <= (ust or np.inf)))
    tavan = s.quantile(0.995)
    genislik = {"Customer_Service_Calls": 1, "Age": 3}.get(sutun)   # tam sayı sütunlarda kutular tam sayılara otursun
    kutular = np.arange(s.min() - 0.5, tavan + genislik, genislik) if genislik else np.linspace(s.min(), tavan, 30)
    for sinif, renk, ad in [(0, MAVI, "Kaldı"), (1, TURUNCU, "Ayrıldı")]:
        eksen.hist(s[egitim["Churned"] == sinif].dropna(), bins=kutular, density=True, histtype="step",
                   linewidth=1.8, color=renk, label=ad)
    eksen.set_title(baslik, fontsize=9)
    eksen.set_yticks([])
eksenler[0, 0].legend(frameon=False, fontsize=8)
kaydet(fig, "sekil1_ornek_veri.png")

# Şekil 2: hedef dağılımı
fig, eksen = plt.subplots(figsize=(6.5, 1.9))
adlar = {"egitim": "Eğitim", "dogrulama": "Doğrulama", "test": "Test"}
for i, (ad, etiket) in enumerate(adlar.items()):
    y = veri["Churned"].iloc[bolme[ad]]
    ayrilan, toplam = int(y.sum()), len(y)
    oran = 100 * ayrilan / toplam
    eksen.barh(i, 100 - oran, color=MAVI, edgecolor="white", linewidth=2, height=0.6, label="Kaldı" if i == 0 else None)
    eksen.barh(i, oran, left=100 - oran, color=TURUNCU, edgecolor="white", linewidth=2, height=0.6,
               label="Ayrıldı" if i == 0 else None)
    yaz = lambda n: f"{n:,}".replace(",", ".")
    eksen.text((100 - oran) / 2, i, yaz(toplam - ayrilan), ha="center", va="center", color="white", weight="bold")
    eksen.text(100 - oran / 2, i, yaz(ayrilan), ha="center", va="center", color="#191919", weight="bold")
eksen.set_yticks(range(3), adlar.values())
eksen.invert_yaxis()
eksen.set_xlabel("Müşterilerin yüzdesi (kutuların içinde müşteri sayısı)")
eksen.set_xlim(0, 100)
eksen.grid(False)
eksen.legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
kaydet(fig, "sekil2_hedef_dagilimi.png")


# Şekil 3 ve E1: öğrenme eğrileri
def egriler(modeller, dosya):
    fig, eksenler = plt.subplots(2, len(modeller), figsize=(2.05 * len(modeller), 3.9), sharey="row", squeeze=False)
    for j, (baslik, onek) in enumerate(modeller):
        for tohum in (42, 43, 44):
            g = pd.read_csv(f"{onek}_gecmis_seed{tohum}.csv")
            for i, olcut in enumerate(["kaybi", "macro_f1"]):
                for kume, renk, ad in [("egitim", MAVI, "Eğitim"), ("dogrulama", TURUNCU, "Doğrulama")]:
                    eksenler[i, j].plot(g["epoch"], g[f"{kume}_{olcut}"], color=renk, linewidth=1.2, alpha=0.85,
                                        label=ad if tohum == 42 else None)
        eksenler[0, j].set_title(baslik, fontsize=9)
        eksenler[1, j].set_xlabel("Epoch")
    eksenler[0, 0].set_ylabel("Kayıp")
    eksenler[1, 0].set_ylabel("Macro-F1")
    eksenler[0, 0].legend(frameon=False, fontsize=8)
    kaydet(fig, dosya)


egriler([("Model A", "model_a"), ("B1", "model_b1"), ("B2 (1e-3)", "model_b2"), ("B3 (1e-3)", "model_b3")],
        "sekil3_ogrenme_egrileri.png")
egriler([("B2 (3e-4), ilk seçim", "model_b2_lr3e-4"), ("B3 (1e-4), ilk seçim", "model_b3_lr1e-4")],
        "sekilE1_ilk_secimler.png")

# Şekil 4: az etiket deneyi
az = oku("az_etiket_sonuclari.json")["sonuclar"]
fig, eksen = plt.subplots(figsize=(6, 2.9))
x = [100 * float(k) for k in az]
for model, renk, ad, isaret in [("A", MAVI, "Model A (sıfırdan)", "o"), ("B3", TURUNCU, "B3 (ön eğitimli)", "s")]:
    eksen.errorbar(x, [v[model]["ortalama"] for v in az.values()], yerr=[v[model]["standart_sapma"] for v in az.values()],
                   color=renk, marker=isaret, markersize=6, linewidth=2, capsize=3, label=ad)
eksen.set_xscale("log")
eksen.set_xticks(x, [f"%{v:g}\n({s['satir']:,})".replace(",", ".") for v, s in zip(x, az.values())])
eksen.minorticks_off()
eksen.set_xlabel("Kullanılan eğitim etiketi oranı (müşteri sayısı)")
eksen.set_ylabel("Doğrulama Macro-F1")
eksen.legend(frameon=False, loc="lower right")
kaydet(fig, "sekil4_az_etiket.png")

# Şekil 5: karışıklık matrisleri (tohum 42; kayıtlı test sonuçlarından, test yeniden ölçülmez)
tek_tek = oku("test_results.json")["tek_tek"]
with plt.rc_context(plt.rcParamsDefault):
    fig, eksenler = plt.subplots(1, 2, figsize=(9, 3.9))
    for eksen, ad in zip(eksenler, ["Model A", "B3 (1e-3)"]):
        m = np.array(tek_tek[f"{ad} | 42"]["karisiklik_matrisi"])
        oran = m / m.sum(axis=1, keepdims=True)
        eksen.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                yuzde = f"{100 * oran[i, j]:.1f}".replace(".", ",")
                eksen.text(j, i, f"{m[i, j]}\n(%{yuzde})", ha="center", va="center", fontsize=12,
                           color="white" if oran[i, j] > 0.5 else "#191919")
        eksen.set_xticks([0, 1], ["Kaldı", "Ayrıldı"])
        eksen.set_yticks([0, 1], ["Kaldı", "Ayrıldı"])
        eksen.set(xlabel="Tahmin", ylabel="Gerçek", title=f"{ad} (tohum 42)")
        eksen.spines[:].set_visible(False)
    fig.suptitle("Test kümesi karışıklık matrisleri (yüzdeler satıra göre)")
    fig.tight_layout()
    fig.savefig(KLASOR / "sekil5_karisiklik.png", dpi=150)
    plt.close(fig)

# Şekil 6: yaş gruplarına göre recall (Model A, tohum 42, test)
grup = pd.read_csv("grup_sonuclari.csv")
yas = grup[grup["grup"].str.startswith("Yaş") & ~grup["grup"].str.contains("bilinmiyor")]
aralik = yas["A recall %95 aralığı"].str.split("-", expand=True).astype(float)
recall = yas["Model A recall"].to_numpy()
fig, eksen = plt.subplots(figsize=(6, 2.5))
eksen.errorbar(range(len(yas)), recall, yerr=[recall - aralik[0], aralik[1] - recall], fmt="o", color=MAVI,
               markersize=7, linewidth=2, capsize=4)
for i, r in enumerate(recall):
    eksen.annotate(f"{r:.3f}".replace(".", ","), (i, r), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
eksen.set_xticks(range(len(yas)), [f"{g.split(': ')[1]}\n({n} ayrılan)" for g, n in zip(yas["grup"], yas["ayrılan"])])
eksen.set_xlim(-0.4, len(yas) - 0.3)
eksen.set_ylabel("Churn recall")
kaydet(fig, "sekil6_yas_recall.png")
print("Şekiller:", sorted(p.name for p in KLASOR.glob("*.png")))
