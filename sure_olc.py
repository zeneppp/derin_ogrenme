"""Bütün modellerin eğitim süresini aynı koşulda, arka arkaya ölçer -> sureler.json

Yalnızca süre ölçümü içindir: burada eğitilen ağırlıklar kaydedilmez ve test kümesi kullanılmaz.
Eğitimler Defter 1-3 ile aynıdır; doğrulama Macro-F1'in kayıtlı değere eşit olduğu da yazılır.
Çalıştırma: python sure_olc.py   (bilgisayarda başka iş çalışmıyorken)
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from metrics import evaluate
from models import ChurnMLP, Encoder, Head


def oku(ad):
    return json.loads(Path(ad).read_text(encoding="utf-8"))


torch.set_num_threads(2)
A, B = oku("model_a_config.json"), oku("model_b_config.json")
A_SONUC, B_SONUC, TABAN = oku("model_a_results.json"), oku("model_b_results.json"), oku("baseline_results.json")
veri = {ad: {k: torch.from_numpy(v) for k, v in np.load(f"hazir_veri/{ad}.npz").items()} for ad in ["egitim", "dogrulama"]}
egt, dog = veri["egitim"], veri["dogrulama"]
kayip_fn = nn.CrossEntropyLoss(weight=torch.tensor(A["sinif_agirliklari"]))


def yeni_model():
    encoder = Encoder(A["sayisal_adet"], A["sinif_sayilari"], A["katmanlar"], A["dropout"])
    return ChurnMLP(encoder, Head(encoder.cikis_boyutu))


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(A["sayisal_adet"], A["sinif_sayilari"], A["katmanlar"], A["dropout"])
        b = list(A["katmanlar"])[::-1]
        parcalar = []
        for g, c in zip(b[:-1], b[1:]):
            parcalar += [nn.Linear(g, c), nn.ReLU()]
        self.govde = nn.Sequential(*parcalar)
        self.sayisal = nn.Linear(b[-1], A["sayisal_adet"])
        self.kategorik = nn.ModuleList(nn.Linear(b[-1], s) for s in A["sinif_sayilari"])

    def kayip(self, girdi, temiz, kat):
        h = self.govde(self.encoder(girdi, kat))
        sayisal, kategorik = self.sayisal(h), [k(h) for k in self.kategorik]
        mse = nn.functional.mse_loss(sayisal, temiz)
        ce = sum(nn.functional.cross_entropy(k, kat[:, i]) for i, k in enumerate(kategorik)) / len(kategorik)
        return mse + ce


def olc(model, v):
    model.eval()
    with torch.no_grad():
        skor = model(v["X_sayisal"], v["X_kategorik"])
        kayip_fn(skor, v["y"]).item()
        p = torch.softmax(skor, dim=1)[:, 1]
    return evaluate(v["y"].numpy(), (p >= A["karar_esigi"]).long().numpy())["macro_f1"]


def ae_olc(ae, v):
    ae.eval()
    with torch.no_grad():
        return ae.kayip(v["X_sayisal"], v["X_sayisal"], v["X_kategorik"]).item()


def dongu(model, parametreler, donuk, lr, wd, adim_kaybi, epoch_sonu):
    """Ortak eğitim döngüsü; epoch_sonu büyük olması istenen bir puan döndürür."""
    opt = torch.optim.AdamW(parametreler, lr=lr, weight_decay=wd)
    en_iyi, en_iyi_epoch = -float("inf"), 0
    for epoch in range(1, A["en_fazla_epoch"] + 1):
        model.train()
        for m in donuk:
            m.eval()
        for i in torch.randperm(len(egt["y"])).split(A["batch"]):
            kayip = adim_kaybi(i)
            opt.zero_grad()
            kayip.backward()
            opt.step()
        puan = epoch_sonu()
        if puan > en_iyi:
            en_iyi, en_iyi_epoch, agirlik = puan, epoch, copy.deepcopy(model.state_dict())
        elif epoch - en_iyi_epoch >= A["sabir"]:
            break
    model.load_state_dict(agirlik)
    return en_iyi


def mlp_egit(model, senaryo, lr, wd, tohum=None):
    basla = time.time()
    if tohum is not None:
        torch.manual_seed(tohum)
    kat = list(model.encoder.katmanlar)
    son = max(i for i, k in enumerate(kat) if isinstance(k, nn.Linear))
    donuk = {"B1": [model.encoder], "B2": [model.encoder.embeddingler, *kat[:son]], "B3": []}[senaryo]
    model.requires_grad_(True)
    for m in donuk:
        m.requires_grad_(False)

    def epoch_sonu():
        olc(model, egt)
        return olc(model, dog)

    f1 = dongu(model, [p for p in model.parameters() if p.requires_grad], donuk, lr, wd,
               lambda i: kayip_fn(model(egt["X_sayisal"][i], egt["X_kategorik"][i]), egt["y"][i]), epoch_sonu)
    return f1, time.time() - basla


sureler, tutarli = {}, {}


def yaz(ad, tohum, sure, f1=None, kayitli=None):
    sureler.setdefault(ad, {})[str(tohum)] = round(sure, 2)
    if f1 is not None:
        tutarli[f"{ad}/{tohum}"] = abs(f1 - kayitli) < 1e-9
    print(f"{ad:12s} tohum {tohum}: {sure:6.1f} sn", "" if f1 is None else f"Macro-F1 {f1:.4f} (kayıtlı {kayitli:.4f})", flush=True)


# Lojistik regresyon (seçilen C, tek eğitim)
X = np.hstack([egt["X_sayisal"].numpy()] + [np.eye(n, dtype="float32")[egt["X_kategorik"][:, j].numpy()][:, 1:]
                                            for j, n in enumerate(A["sinif_sayilari"])])
basla = time.time()
try:
    ayar = {"alpha": 1 / TABAN["lojistik_regresyon"]["secilen_C"]}
    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42, **ayar).fit(X, egt["y"].numpy())
except TypeError:      # eski scikit-learn sürümlerinde parametrenin adı C
    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42,
                       C=TABAN["lojistik_regresyon"]["secilen_C"]).fit(X, egt["y"].numpy())
yaz("lojistik", 42, time.time() - basla)

kosullar = {**{s: (s, a, B_SONUC[s]) for s, a in B["senaryolar"].items()},
            **{ad: (ad[:2], a, B_SONUC["onceki_secimler"][ad]) for ad, a in B["onceki_secimler"].items()}}
for t in A["tohumlar"]:
    # Model A: tohum model kurulmadan önce verilir (Defter 2 ile aynı)
    basla = time.time()
    torch.manual_seed(t)
    f1, _ = mlp_egit(yeni_model(), "B3", A["lr"], A["weight_decay"])
    yaz("A", t, time.time() - basla, f1, A_SONUC["tohumlar"][str(t)]["macro_f1"])

    basla = time.time()
    torch.manual_seed(t)
    ae, g = Autoencoder(), B["autoencoder"]["gurultu"]

    def ae_adim(i):
        temiz = egt["X_sayisal"][i]
        return ae.kayip(temiz + g * torch.randn_like(temiz), temiz, egt["X_kategorik"][i])

    def ae_sonu():
        ae_olc(ae, egt)
        return -ae_olc(ae, dog)

    dongu(ae, ae.parameters(), [], B["autoencoder"]["lr"], B["autoencoder"]["weight_decay"], ae_adim, ae_sonu)
    yaz("autoencoder", t, time.time() - basla)

    torch.manual_seed(t)
    b1 = yeni_model()
    b1.encoder.load_state_dict(ae.encoder.state_dict())
    for ad, (senaryo, a, kayit) in kosullar.items():
        model = b1 if senaryo == "B1" else copy.deepcopy(b1)
        f1, sure = mlp_egit(model, senaryo, a["lr"], a["weight_decay"], tohum=t)
        yaz(ad, t, sure, f1, kayit["tohumlar"][str(t)]["macro_f1"])

Path("sureler.json").write_text(json.dumps({
    "aciklama": "Aynı bilgisayarda, başka iş çalışmazken arka arkaya ölçülen eğitim süreleri (sn). B1-B3 süreleri yalnızca kendi aşamasıdır.",
    "sureler": sureler, "dogrulama_f1_kayitliyla_ayni": tutarli}, ensure_ascii=False, indent=2), encoding="utf-8")
print("Doğrulama Macro-F1 kayıtlıyla aynı mı:", all(tutarli.values()))
