"""Model A ve Model B'nin ortak parçaları: Encoder ve Head."""
import torch
from torch import nn


class Encoder(nn.Module):
    """Kategorik embedding'ler + sayısal sütunlar -> gizli katmanlar."""

    def __init__(self, sayisal_adet, sinif_sayilari, katmanlar=(64, 32), dropout=0.0, en_buyuk_embedding=10):
        super().__init__()
        self.embeddingler = nn.ModuleList(
            nn.Embedding(n, min(en_buyuk_embedding, (n + 1) // 2)) for n in sinif_sayilari)
        giris = sayisal_adet + sum(e.embedding_dim for e in self.embeddingler)
        parcalar = []
        for cikis in katmanlar:
            parcalar += [nn.Linear(giris, cikis), nn.ReLU()]
            if dropout > 0:
                parcalar.append(nn.Dropout(dropout))
            giris = cikis
        self.katmanlar = nn.Sequential(*parcalar)
        self.cikis_boyutu = giris

    def forward(self, x_sayisal, x_kategorik):
        vektorler = [e(x_kategorik[:, i]) for i, e in enumerate(self.embeddingler)]
        return self.katmanlar(torch.cat([x_sayisal, *vektorler], dim=1))


class Head(nn.Module):
    """Encoder çıktısı -> 2 sınıf skoru."""

    def __init__(self, giris, sinif_adedi=2):
        super().__init__()
        self.cikis = nn.Linear(giris, sinif_adedi)

    def forward(self, z):
        return self.cikis(z)


class ChurnMLP(nn.Module):
    """Encoder ile Head'i birleştirir."""

    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x_sayisal, x_kategorik):
        return self.head(self.encoder(x_sayisal, x_kategorik))
