"""
Tas-Kagit-Makas modelini egitir ve degerlendirir.

Ne yapar:
  1. veri/kayitlar.csv dosyasini okur (kayit.py'nin urettigi).
  2. Veriyi KISIYE ya da ATISA gore boler (ayni atisin kareleri hem egitimde
     hem testte olmasin diye; kare bazli bolmek sahte yuksek sonuc verir).
  3. Hazir egitilmis ResNet18 uzerine transfer learning yapar.
  4. Test setinde:
       - genel dogruluk
       - karisiklik matrisi
       - "bipten kac ms sonra" dogruluk tablosu ve grafigi   <-- projenin asil sonucu
  5. Modeli modeller/model.pt olarak kaydeder (oyun.py bunu kullanacak).

Kullanim:
  python egit.py                          # tek kisi varsa atislari %80/%20 boler
  python egit.py --test_kisi ahmet        # ahmet'i hic gormeden test eder
  python egit.py --epoch 15 --pencere 0 700
"""

import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEKILLER = ["tas", "kagit", "makas"]
MS_DILIMLERI = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 300), (300, 500), (500, 701)]
HAREKET_DILIMLERI = [(0, 50), (50, 100), (100, 150), (150, 250), (250, 400), (400, 701)]


# ------------------------------------------------------------------ veri
class TKMVeri(Dataset):
    def __init__(self, satirlar, donusum):
        self.satirlar = satirlar
        self.donusum = donusum

    def __len__(self):
        return len(self.satirlar)

    def __getitem__(self, i):
        s = self.satirlar[i]
        img = Image.open(s["dosya"]).convert("RGB")
        return self.donusum(img), SEKILLER.index(s["sekil"]), int(s["ms"])


def atisa_gore_ayir(satirlar, oran, tohum):
    """Atislarin %oran'ini ayir (her sekilden ayni oranda). Ayni atisin kareleri hep ayni tarafta."""
    atislar = defaultdict(list)
    for s in satirlar:
        atislar[(s["kisi"], s["atis"], s["sekil"])].append(s)
    rnd = random.Random(tohum)
    kalan, ayrilan = [], []
    for sekil in SEKILLER:
        anahtarlar = sorted(k for k in atislar if k[2] == sekil)
        rnd.shuffle(anahtarlar)
        n = max(1, int(round(len(anahtarlar) * oran))) if anahtarlar else 0
        for j, k in enumerate(anahtarlar):
            (ayrilan if j < n else kalan).extend(atislar[k])
    return kalan, ayrilan


def ortam_adi(s):
    return s.get("ortam") or "oda1"


def veriyi_bol(satirlar, test_kisi, test_oran, tohum, test_atis=None, test_ortam=None):
    """test_atis 'A-B' verilmisse o numarali atislar test (or. yeni oturum);
    kisi verilmisse o kisi test; hicbiri yoksa atislarin %test_oran'i test."""
    if test_ortam:
        test = [s for s in satirlar if ortam_adi(s) == test_ortam]
        egitim = [s for s in satirlar if ortam_adi(s) != test_ortam]
        return egitim, test, f"ortama gore (test ortami: {test_ortam})"
    if test_atis:
        a, b = (int(v) for v in test_atis.split("-"))
        test = [s for s in satirlar if a <= int(s["atis"]) <= b]
        egitim = [s for s in satirlar if not a <= int(s["atis"]) <= b]
        return egitim, test, f"atis numarasina gore (test: {a}-{b})"
    if test_kisi:
        egitim = [s for s in satirlar if s["kisi"] != test_kisi]
        test = [s for s in satirlar if s["kisi"] == test_kisi]
        return egitim, test, f"kisiye gore (test kisi: {test_kisi})"
    egitim, test = atisa_gore_ayir(satirlar, test_oran, tohum)
    return egitim, test, f"atisa gore (%{int(test_oran * 100)} test)"


# ------------------------------------------------------------------ model
def model_kur(onegitim=True):
    agirlik = models.ResNet18_Weights.DEFAULT if onegitim else None
    model = models.resnet18(weights=agirlik)
    model.fc = nn.Linear(model.fc.in_features, len(SEKILLER))
    return model


def degerlendir(model, yukleyici, cihaz):
    model.eval()
    gercek, tahmin, msler = [], [], []
    with torch.no_grad():
        for x, y, ms in yukleyici:
            cikti = model(x.to(cihaz))
            tahmin += cikti.argmax(1).cpu().tolist()
            gercek += y.tolist()
            msler += ms.tolist()
    return np.array(gercek), np.array(tahmin), np.array(msler)


def ortalama_kayip(model, yukleyici, cihaz):
    model.eval()
    kayip, n = 0.0, 0
    with torch.no_grad():
        for x, y, _ in yukleyici:
            kayip += nn.functional.cross_entropy(model(x.to(cihaz)), y.to(cihaz), reduction="sum").item()
            n += len(y)
    return kayip / max(n, 1)


def karisiklik_matrisi(gercek, tahmin):
    m = np.zeros((len(SEKILLER), len(SEKILLER)), int)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    return m


# ------------------------------------------------------------------ ana program
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default="veri")
    ap.add_argument("--test_kisi", default=None, help="bu kisi sadece testte kullanilir")
    ap.add_argument("--test_oran", type=float, default=0.2)
    ap.add_argument("--test_ortam", default=None, help="bu ortamda kaydedilen atislar test (or. gece)")
    ap.add_argument("--test_atis", default=None,
                    help="bu numarali atislar test, or. 33-63 (eski oturumla egit, yeni oturumla test)")
    ap.add_argument("--dogrulama_oran", type=float, default=0.15,
                    help="egitim atislarinin bu kadari en iyi epoch'u secmek icin ayrilir")
    ap.add_argument("--pencere", type=int, nargs=2, default=[0, 700],
                    help="bipten sonra hangi ms araligindaki kareler kullanilsin")
    ap.add_argument("--hareket_oncesi", choices=["at", "tut"], default="at",
                    help="kagit/makas atislarinda parmaklar acilmadan onceki (yumruk) kareleri at")
    ap.add_argument("--epoch", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--boyut", type=int, default=160, help="modele giren resim boyutu")
    ap.add_argument("--onegitimsiz", action="store_true", help="hazir agirliklari indirme (test icin)")
    ap.add_argument("--cikti", default="modeller")
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    if args.cikti == "modeller" and (args.test_ortam or args.test_atis or args.test_kisi):
        # deney calistirmasi oyunun kullandigi modeller/model.pt'yi ezmesin
        args.cikti = os.path.join("modeller", "deney_" + (f"ortam_{args.test_ortam}" if args.test_ortam
                                                         else f"atis_{args.test_atis}" if args.test_atis
                                                         else f"kisi_{args.test_kisi}"))
        print(f"Deney ciktilari: {args.cikti} (oyun modeli degismez)")

    random.seed(args.tohum)
    np.random.seed(args.tohum)
    torch.manual_seed(args.tohum)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {cihaz}" + (f" ({torch.cuda.get_device_name(0)})" if cihaz == "cuda" else ""))

    # ---------------------------------------------- veri
    with open(os.path.join(args.klasor, "kayitlar.csv"), newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    a, b = args.pencere
    satirlar = [s for s in satirlar if a <= int(s["ms"]) <= b and os.path.exists(s["dosya"])]
    if args.hareket_oncesi == "at":
        # kagit/makas atisinda parmaklar daha acilmamissa resim aslinda yumruktur;
        # "kagit" etiketiyle ogretmek modeli sasirtir, bu kareler atilir
        once = len(satirlar)
        satirlar = [s for s in satirlar if not (s["sekil"] != "tas" and s.get("baslangic_ms")
                                                and int(s["ms"]) < int(s["baslangic_ms"]))]
        print(f"Parmaklar acilmadan onceki {once - len(satirlar)} kagit/makas karesi atildi.")
    if not satirlar:
        print("Kullanilacak kare bulunamadi. Once kayit.py ile veri toplayin.")
        return
    egitim, test, bolme = veriyi_bol(satirlar, args.test_kisi, args.test_oran, args.tohum, args.test_atis, args.test_ortam)
    # en iyi epoch test setine bakilarak SECILMEZ (yoksa test sonucu gercekte oldugundan iyi cikar);
    # bunun icin egitimden ayri bir dogrulama seti ayrilir
    egitim, dogrulama = atisa_gore_ayir(egitim, args.dogrulama_oran, args.tohum + 1)
    kisiler = sorted({s["kisi"] for s in satirlar})
    print(f"Kisiler: {', '.join(kisiler)} | ortamlar: {', '.join(sorted({ortam_adi(s) for s in satirlar}))} "
          f"| bolme: {bolme}")
    for ad, kume in (("Egitim", egitim), ("Dogrulama", dogrulama), ("Test", test)):
        atis = len({(s["kisi"], s["atis"]) for s in kume})
        sayim = {k: sum(1 for s in kume if s["sekil"] == k) for k in SEKILLER}
        print(f"  {ad}: {len(kume)} kare, {atis} atis  {sayim}")
    if not egitim or not test:
        print("Egitim ya da test seti bos. Daha fazla veri toplayin.")
        return

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    egitim_donusum = transforms.Compose([
        transforms.RandomResizedCrop(args.boyut, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),          # sag el / sol el
        transforms.RandomRotation(12),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(), norm])
    test_donusum = transforms.Compose([
        transforms.Resize((args.boyut, args.boyut)), transforms.ToTensor(), norm])

    egitim_yuk = DataLoader(TKMVeri(egitim, egitim_donusum), batch_size=args.batch, shuffle=True, num_workers=0)
    test_yuk = DataLoader(TKMVeri(test, test_donusum), batch_size=args.batch, shuffle=False, num_workers=0)
    dog_yuk = DataLoader(TKMVeri(dogrulama, test_donusum), batch_size=args.batch, shuffle=False, num_workers=0)

    # ---------------------------------------------- egitim
    model = model_kur(onegitim=not args.onegitimsiz).to(cihaz)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    kayip_fn = nn.CrossEntropyLoss()
    gecmis = []
    en_iyi = (-1.0, 0.0)
    os.makedirs(args.cikti, exist_ok=True)
    model_yol = os.path.join(args.cikti, "model.pt")

    for ep in range(1, args.epoch + 1):
        model.train()
        t0 = time.time()
        toplam, dogru, kayip_top = 0, 0, 0.0
        for x, y, _ in egitim_yuk:
            x, y = x.to(cihaz), y.to(cihaz)
            optim.zero_grad()
            cikti = model(x)
            kayip = kayip_fn(cikti, y)
            kayip.backward()
            optim.step()
            kayip_top += kayip.item() * len(y)
            dogru += (cikti.argmax(1) == y).sum().item()
            toplam += len(y)
        g, t, _ = degerlendir(model, dog_yuk, cihaz)
        dog_dog = (g == t).mean()
        dog_kayip = ortalama_kayip(model, dog_yuk, cihaz)
        g, t, _ = degerlendir(model, test_yuk, cihaz)
        test_dog = (g == t).mean()
        gecmis.append({"epoch": ep, "egitim_kayip": kayip_top / toplam, "egitim_dogruluk": dogru / toplam,
                       "dogrulama_dogruluk": float(dog_dog), "test_dogruluk": float(test_dog)})
        print(f"Epoch {ep:2d}/{args.epoch} | kayip {kayip_top / toplam:.3f} | "
              f"egitim %{100 * dogru / toplam:.1f} | dogrulama %{100 * dog_dog:.1f} (kayip {dog_kayip:.3f}) | "
              f"test %{100 * test_dog:.1f} | {time.time() - t0:.0f} sn")
        # dogrulama dogrulugu esitse (or. ikisi de %100) dogrulama kaybi dusuk olan secilir
        if (dog_dog, -dog_kayip) > en_iyi:
            en_iyi = (dog_dog, -dog_kayip)
            torch.save({"model": model.state_dict(), "sekiller": SEKILLER, "boyut": args.boyut,
                        "pencere": args.pencere}, model_yol)

    # ---------------------------------------------- degerlendirme (en iyi model)
    model.load_state_dict(torch.load(model_yol, map_location=cihaz)["model"])
    g, t, ms = degerlendir(model, test_yuk, cihaz)
    km = karisiklik_matrisi(g, t)
    print(f"\nDogrulamaya gore secilen model: test dogrulugu %{100 * (g == t).mean():.1f}  ->  {model_yol}")
    print("\nKarisiklik matrisi (satir = gercek, sutun = tahmin):")
    print("          " + "".join(f"{s:>8}" for s in SEKILLER))
    for i, s in enumerate(SEKILLER):
        print(f"{s:>8}  " + "".join(f"{v:>8}" for v in km[i]))

    print("\nBipten sonra gecen sureye gore dogruluk:")
    dilim_sonuc = []
    for lo, hi in MS_DILIMLERI:
        maske = (ms >= lo) & (ms < hi)
        if maske.sum() == 0:
            continue
        dog = float((g[maske] == t[maske]).mean())
        dilim_sonuc.append({"aralik_ms": f"{lo}-{hi}", "orta_ms": (lo + hi) / 2,
                            "dogruluk": dog, "kare": int(maske.sum())})
        print(f"  {lo:>3}-{hi:<3} ms : %{100 * dog:5.1f}   ({maske.sum()} kare)")

    # hareket baslangicina gore (asil arastirma sorusu): parmaklar acilmaya basladiktan
    # kac ms sonra kagit/makas dogru taninabiliyor?
    bas = np.array([float(s["baslangic_ms"]) if s.get("baslangic_ms") else np.nan for s in test])
    fark = ms - bas
    print("\nParmaklar acilmaya basladiktan sonra gecen sureye gore dogruluk (kagit/makas):")
    hareket_sonuc = []
    for lo, hi in HAREKET_DILIMLERI:
        maske = ~np.isnan(fark) & (fark >= lo) & (fark < hi)
        if maske.sum() == 0:
            continue
        dog = float((g[maske] == t[maske]).mean())
        hareket_sonuc.append({"aralik_ms": f"{lo}-{hi}", "orta_ms": (lo + hi) / 2,
                              "dogruluk": dog, "kare": int(maske.sum())})
        print(f"  {lo:>3}-{hi:<3} ms : %{100 * dog:5.1f}   ({maske.sum()} kare)")

    sonuc = {"bolme": bolme, "test_atis_sayisi": len({(s["kisi"], s["atis"]) for s in test}), "pencere": args.pencere, "kisiler": kisiler,
             "test_dogruluk": float((g == t).mean()), "karisiklik_matrisi": km.tolist(),
             "zaman_dogruluk": dilim_sonuc, "hareketten_sonra_dogruluk": hareket_sonuc,
             "gecmis": gecmis}
    with open(os.path.join(args.cikti, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)

    # ---------------------------------------------- grafikler
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(21, 4.5))
        ax[0].plot([h["epoch"] for h in gecmis], [h["egitim_dogruluk"] for h in gecmis], "o-", label="egitim")
        ax[0].plot([h["epoch"] for h in gecmis], [h["dogrulama_dogruluk"] for h in gecmis], "o-", label="dogrulama")
        ax[0].plot([h["epoch"] for h in gecmis], [h["test_dogruluk"] for h in gecmis], "o-", label="test")
        ax[0].set(title="Dogruluk / epoch", xlabel="epoch", ylabel="dogruluk", ylim=(0, 1.02))
        ax[0].legend()
        ax[1].imshow(km, cmap="Blues")
        ax[1].set(xticks=range(3), yticks=range(3), xticklabels=SEKILLER, yticklabels=SEKILLER,
                  title="Karisiklik matrisi", xlabel="tahmin", ylabel="gercek")
        for i in range(3):
            for j in range(3):
                ax[1].text(j, i, km[i, j], ha="center", va="center")
        ax[2].plot([d["orta_ms"] for d in dilim_sonuc], [d["dogruluk"] for d in dilim_sonuc], "o-")
        ax[2].axhline(1 / 3, ls="--", c="gray", label="rastgele tahmin")
        ax[2].set(title="Bipten sonra gecen sure - dogruluk", xlabel="ms", ylabel="dogruluk", ylim=(0, 1.02))
        ax[2].legend()
        ax[3].plot([d["orta_ms"] for d in hareket_sonuc], [d["dogruluk"] for d in hareket_sonuc], "o-", c="tab:orange")
        ax[3].axhline(0.5, ls="--", c="gray", label="kagit/makas yazi-tura")
        ax[3].set(title="Parmaklar acilmaya basladiktan sonra - dogruluk", xlabel="ms",
                  ylabel="dogruluk", ylim=(0, 1.02))
        ax[3].legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.cikti, "sonuc.png"), dpi=120)
        print(f"Grafikler: {os.path.join(args.cikti, 'sonuc.png')}")
    except Exception as e:
        print(f"Grafik cizilemedi ({e}). matplotlib kurulu mu?")


if __name__ == "__main__":
    main()
