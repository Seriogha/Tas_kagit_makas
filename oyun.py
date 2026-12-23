"""
Hic yenilmeyen Tas-Kagit-Makas - canli oyun

Tuslar:
  SPACE : yeni el (3-2-1, "1" de elini ac)
  1/2/3 : el bitince ne yaptigini soyle (1 tas, 2 kagit, 3 makas)
  Q     : cikis
  (gizli: H mod HILE/DURUST, R skor sifirla, C kamera, E pozlama)

Ne yaptigini soylemeden SPACE'e basarsan o el sayilmaz ve veriye eklenmez.

Onaylanan eller hem oyun_kayitlari.csv'ye yazilir hem de veri setine eklenir
(veri/kareler/..., kaynak = oyun). Oynadikca veri seti buyur.

Kullanim:
  python oyun.py --kamera 1 --kisi server
"""

import argparse
import csv
import os
import random
import time
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from ortak import (SEKILLER, AD, RENK, KAZANAN, KAM_W, KAM_H, KART, KART2, YAZI, SOLUK, SARI,
                   YESIL, KIRMIZI, KameraOkuyucu, KutuTakip, HareketOlcer, Ekran, goruntu_var_mi,
                   kirp, veri_oku, veri_yaz, fps_renk, font, bip, MEDIAPIPE_VAR, MEDIAPIPE_NEDEN)

W, H = 1180, 620
KX, KY = 20, 72
PX = 680
PW = W - PX - 20
IZLEME_BASI_MS = -300        # bipten bu kadar once izlemeye basla (erken acanlar icin)
OYUN_SONU_MS = 700
OYUNCU_PENCERE = (450, 700)  # oyuncunun son seklinin okundugu aralik
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
OYUN_ALANLAR = ["zaman", "kisi", "mod", "baslangic_ms", "karar_ms", "tepki_ms", "bilgisayar",
                "model_okuma", "gercek", "sonuc", "gecerli", "p_tas", "p_kagit", "p_makas", "fps"]


class Tahminci:
    def __init__(self, yol):
        paket = torch.load(yol, map_location="cpu")
        self.cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        self.sekiller = paket.get("sekiller", SEKILLER)
        self.boyut = paket.get("boyut", 160)
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.sekiller))
        self.model.load_state_dict(paket["model"])
        self.model.to(self.cihaz).eval()

    @torch.no_grad()
    def olasilik(self, kirpik224_bgr):
        img = cv2.resize(kirpik224_bgr, (self.boyut, self.boyut))
        img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.cihaz)
        return torch.softmax(self.model(x), 1)[0].cpu().numpy()


def karar_ver(ms, p, baslangic, sekiller, esik, tas_ms, son_karar_ms):
    """Oyuncunun ne yapacagini tahmin et. Doner: (sekil, neden) ya da None.
    - Parmaklar aciliyorsa: model kagit/makas icin yeterince eminse o (en gec son_karar_ms).
    - tas_ms'ye kadar hareket yoksa: el ya yumruk ya da ZATEN acik. Model acik el
      goruyorsa (kagit/makas >= esik) onu, gormuyorsa tas.
      (Hareket yokken yumrugu makas sanma hatasini esik engeller.)"""
    i_tas = sekiller.index("tas")
    q = p.copy()
    q[i_tas] = 0
    j = int(np.argmax(q))
    if baslangic is not None:
        if p[j] >= esik or ms >= son_karar_ms:
            return sekiller[j], "acilirken"
        return None
    if ms >= tas_ms:
        if p[j] >= esik:
            return sekiller[j], "zaten_acik"
        return "tas", "hareketsiz"
    return None


def sonuc_bul(bilgisayar, oyuncu):
    if bilgisayar == oyuncu:
        return "berabere"
    return "bilgisayar" if KAZANAN[oyuncu] == bilgisayar else "oyuncu"


# ------------------------------------------------------------------ ekran
def ekran_ciz(d, kare, kutu, durum, simdi, bir_ani, aralik, sekiller):
    e = Ekran(W, H)
    # ust cubuk
    e.yazi("Taş · Kağıt · Makas", (20, 14), 22, YAZI, kalin=True)
    e.rozet(f"MOD: {'HİLE' if d['mod'] == 'HILE' else 'DÜRÜST'}", 236, 18,
            KIRMIZI if d["mod"] == "HILE" else KART2, YAZI)
    x = W - 20
    for metin, renk in [(f"el takibi {'açık' if MEDIAPIPE_VAR else 'kapalı'}", YESIL if MEDIAPIPE_VAR else KIRMIZI),
                        (f"pozlama {d['pozlama']}", KART2), (f"{d['fps']} fps", fps_renk(d["fps"])),
                        (f"kamera {d['kamera_no']}", KART2)]:
        sol, _, sag, _ = e.d.textbbox((0, 0), metin, font=font(13, True))
        x -= (sag - sol + 20)
        e.rozet(metin, x, 18, renk, (0, 0, 0) if renk in (YESIL, SARI) else YAZI)
        x -= 8

    # kamera
    e.kamera(kare, KX, KY)
    if kutu:
        e.kutu(kutu, KX, KY, YESIL if durum in ("hazir", "sonuc") else KIRMIZI)
    if durum == "sayim":
        rakam = max(2, int(np.ceil((bir_ani - simdi) / aralik)) + 1)
        e.yazi(str(rakam), (KX + KAM_W // 2, KY + 60), 72, YAZI, kalin=True, hiza="orta", golge=True)
    elif durum == "oyun" and simdi >= bir_ani and not d["bilgisayar"]:
        e.yazi("1!", (KX + KAM_W // 2, KY + 60), 72, KIRMIZI, kalin=True, hiza="orta", golge=True)
    if durum in ("oyun", "sonuc") and d["bilgisayar"]:
        e.d.rectangle([KX, KY + KAM_H - 84, KX + KAM_W, KY + KAM_H], fill=RENK[d["bilgisayar"]])
        e.yazi(f"BİLGİSAYAR: {AD[d['bilgisayar']]}", (KX + KAM_W // 2, KY + KAM_H - 42), 40,
               (255, 255, 255), kalin=True, hiza="orta", golge=True)

    # mesaj + tuslar
    e.yazi(d["mesaj"], (KX, KY + KAM_H + 14), 16, d["mesaj_renk"], kalin=True)
    x = KX
    for t in ["SPACE  yeni el", "1 / 2 / 3  ne yaptın", "Q  çıkış"]:
        x = e.rozet(t, x, KY + KAM_H + 44, KART2, SOLUK, 12)

    # bilgisayar karti
    y = KY
    e.kart(PX, y, PW, 118)
    e.yazi("BİLGİSAYAR", (PX + 18, y + 14), 13, SOLUK, kalin=True)
    if d["bilgisayar"]:
        e.kart(PX + 18, y + 38, 200, 64, RENK[d["bilgisayar"]], 12)
        e.yazi(AD[d["bilgisayar"]], (PX + 118, y + 70), 30, (255, 255, 255), kalin=True, hiza="orta")
        if d["karar_ms"] is not None:
            neden = {"acilirken": f"parmaklar açılırken ({d['tepki_ms']:+d} ms)" if d["tepki_ms"] is not None
                     else "parmaklar açılırken",
                     "zaten_acik": "elin zaten açıktı", "hareketsiz": "elin kıpırdamadı → taş",
                     "rastgele": "rastgele seçti"}.get(d["neden"], "")
            e.yazi(neden, (PX + 236, y + 46), 16, YAZI, kalin=True)
            e.yazi(f"bipten {d['karar_ms']:+d} ms sonra", (PX + 236, y + 74), 13, SOLUK)
    else:
        e.kart(PX + 18, y + 38, 200, 64, KART2, 12)
        e.yazi("?", (PX + 118, y + 70), 30, SOLUK, kalin=True, hiza="orta")

    # sen + sonuc
    y += 128
    yarim = (PW - 10) // 2
    bekliyor = durum == "sonuc" and d["onay"] is None
    e.kart(PX, y, yarim, 92, kenar=SARI if bekliyor else None)
    e.kart(PX + yarim + 10, y, yarim, 92)
    e.yazi("SEN", (PX + 18, y + 14), 13, SOLUK, kalin=True)
    e.yazi("SONUÇ", (PX + yarim + 28, y + 14), 13, SOLUK, kalin=True)
    if d["gercek"]:
        e.yazi(AD[d["gercek"]], (PX + 18, y + 40), 26, RENK[d["gercek"]], kalin=True)
    elif bekliyor:
        e.yazi("1 Taş · 2 Kağıt · 3 Makas", (PX + 18, y + 44), 15, SARI, kalin=True)
        e.yazi("ne yaptın?", (PX + 18, y + 70), 12, SOLUK)
    if d["sonuc"]:
        metin, renk = {"bilgisayar": ("BİLGİSAYAR", KIRMIZI), "oyuncu": ("SEN KAZANDIN", YESIL),
                       "berabere": ("BERABERE", SOLUK)}[d["sonuc"]]
        e.yazi(metin, (PX + yarim + 28, y + 40), 22, renk, kalin=True)
        if d["sonuc"] == "bilgisayar":
            e.yazi("kazandı", (PX + yarim + 28, y + 68), 13, SOLUK)

    # zaman cizelgesi
    y += 102
    e.kart(PX, y, PW, 150)
    e.yazi("SON EL · ZAMAN ÇİZELGESİ", (PX + 18, y + 12), 13, SOLUK, kalin=True)
    for i, s in enumerate(sekiller):
        e.yazi(AD[s], (PX + PW - 150 + i * 52, y + 12), 11, RENK[s], kalin=True)
    seriler = [(RENK[s], [(m, p[i]) for m, p in d["gozlem"]]) for i, s in enumerate(sekiller)]
    isaret = [(0, YAZI, "bip"), (d["baslangic_ms"], SARI, "hareket")]
    if d["karar_ms"] is not None and d["mod"] == "HILE":
        isaret.append((d["karar_ms"], RENK[d["bilgisayar"]] if d["bilgisayar"] else YAZI, "karar"))
    e.grafik(PX + 12, y + 34, PW - 24, 106, seriler, isaret)

    # model su an
    y += 160
    e.kart(PX, y, PW, 44)
    e.yazi("MODEL ŞU AN", (PX + 18, y + 14), 12, SOLUK, kalin=True)
    for i, s in enumerate(sekiller):
        bx = PX + 120 + i * 112
        e.cubuk(bx, y + 17, 70, 10, float(d["p"][i]), RENK[s])
        e.yazi(f"%{100 * d['p'][i]:.0f}", (bx + 76, y + 12), 12, SOLUK)

    # skor
    y += 54
    e.kart(PX, y, PW, KY + KAM_H - y)
    s = d["skor"]
    e.yazi("SKOR", (PX + 18, y + 12), 12, SOLUK, kalin=True)
    e.yazi(f"bilgisayar {s['bilgisayar']}   ·   berabere {s['berabere']}   ·   sen {s['oyuncu']}",
           (PX + 80, y + 9), 15, YAZI, kalin=True)
    st = d["istatistik"]
    if st["n"]:
        e.yazi(f"HİLE · {st['n']} el · bilgisayar kazandı %{st['kazanma']:.0f} · ort. tepki " + (f"{st['tepki']:.0f} ms" if st['tepki'] is not None else "—"),
               (PX + 18, y + 34), 12, SOLUK)
    return e.bitir()


# ------------------------------------------------------------------ ana program
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join("modeller", "model.pt"))
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--kisi", default="oyuncu", help="oynayan kisi (veri setine bu isimle eklenir)")
    ap.add_argument("--aralik", type=float, default=0.8)
    ap.add_argument("--esik", type=float, default=0.8, help="kagit/makas karari icin gereken guven")
    ap.add_argument("--tas_ms", type=int, default=120, help="bu ana kadar hareket yoksa tas")
    ap.add_argument("--son_karar_ms", type=int, default=350)
    ap.add_argument("--kayit", default="oyun_kayitlari.csv")
    ap.add_argument("--veri", default="veri")
    ap.add_argument("--ortam", default="oyun", help="onaylanan eller veri setine bu ortam adiyla eklenir")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"Model bulunamadi: {args.model}. Once python egit.py calistirin.")
        return
    tahminci = Tahminci(args.model)
    sekiller = tahminci.sekiller
    kisi = args.kisi.lower().replace(" ", "_")
    print(f"Model yuklendi ({tahminci.cihaz}).")
    print("El takibi: ACIK" if MEDIAPIPE_VAR else f"El takibi: KAPALI ({MEDIAPIPE_NEDEN})")
    kam = KameraOkuyucu(args.kamera)
    takip = KutuTakip()

    d = {"mod": "HILE", "skor": {"bilgisayar": 0, "oyuncu": 0, "berabere": 0},
         "p": np.zeros(len(sekiller)), "kamera_no": args.kamera, "fps": 0, "pozlama": kam.pozlama,
         "mesaj": "", "mesaj_renk": YAZI, "gozlem": [], "istatistik": {"n": 0}}

    def el_sifirla():
        d.update({"bilgisayar": None, "karar_ms": None, "tepki_ms": None, "baslangic_ms": None,
                  "model_okuma": None, "gercek": None, "sonuc": None, "onay": None,
                  "karar_p": None, "gozlem": [], "neden": None})
    el_sifirla()

    hile_elleri = []          # (kazandi_mi, tepki_ms) onayli HILE elleri

    def istatistik_guncelle():
        n = len(hile_elleri)
        if n:
            tepkiler = [t for _, t in hile_elleri if t is not None]
            d["istatistik"] = {"n": n, "kazanma": 100 * sum(k for k, _ in hile_elleri) / n,
                               "tepki": float(np.mean(tepkiler)) if tepkiler else None}

    def el_kaydet(onay):
        """Eli oyun_kayitlari.csv'ye yazar; onayliysa kareleri veri setine ekler."""
        yeni = not os.path.exists(args.kayit)
        kp = d["karar_p"] if d["karar_p"] is not None else [np.nan] * 3
        with open(args.kayit, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if yeni:
                w.writerow(OYUN_ALANLAR)
            w.writerow([datetime.now().isoformat(timespec="seconds"), kisi, d["mod"],
                        d["baslangic_ms"] if d["baslangic_ms"] is not None else "",
                        d["karar_ms"], d["tepki_ms"] if d["tepki_ms"] is not None else "",
                        d["bilgisayar"], d["model_okuma"], d["gercek"] or "", d["sonuc"],
                        1 if onay == "onay" else "", *[f"{v:.3f}" for v in kp], kam.fps])
        if onay == "onay" and el_kareleri:
            csv_yol = os.path.join(args.veri, "kayitlar.csv")
            satirlar = veri_oku(csv_yol)
            no = max([int(s["atis"]) for s in satirlar if s["kisi"] == kisi], default=0) + 1
            klasor = os.path.join(args.veri, "kareler", d["gercek"])
            tam_dir = os.path.join(args.veri, "tam", f"{kisi}_{no:03d}_{d['gercek']}")
            os.makedirs(klasor, exist_ok=True)
            os.makedirs(tam_dir, exist_ok=True)
            for ms, kirpik, tam in el_kareleri:
                ad = f"{kisi}_{no:03d}_{ms:+05d}ms.jpg"
                yol = os.path.join(klasor, ad)
                cv2.imwrite(yol, kirpik)
                cv2.imwrite(os.path.join(tam_dir, ad), tam)
                satirlar.append({"kisi": kisi, "ortam": args.ortam, "atis": no, "sekil": d["gercek"], "dosya": yol.replace("\\", "/"),
                                 "ms": ms, "fps": kam.fps, "kaynak": "oyun",
                                 "baslangic_ms": "" if d["baslangic_ms"] is None else d["baslangic_ms"]})
            veri_yaz(csv_yol, satirlar)
            if d["mod"] == "HILE":
                hile_elleri.append((d["sonuc"] == "bilgisayar", d["tepki_ms"]))
                istatistik_guncelle()

    durum = "hazir"
    kutu = kilit = None
    bir_ani = 0.0
    son_bip = 0
    son_islenen_t = 0.0
    olcer = None
    el_kareleri = []
    son_sayac = -1
    bekleyen_tus = None
    pencere = "Hic Yenilmeyen Tas Kagit Makas"
    cv2.namedWindow(pencere)

    while True:
        _, kare, sayac = kam.son_kare()
        if sayac == son_sayac:
            t = cv2.waitKey(2) & 0xFF
            if t != 255:
                bekleyen_tus = t
            continue
        son_sayac = sayac
        simdi = time.perf_counter()
        canli = goruntu_var_mi(kare)
        if kare is None:
            kare = np.zeros((KAM_H, KAM_W, 3), np.uint8)
        d["fps"] = kam.fps

        if durum in ("hazir", "sonuc"):
            kutu = takip.guncelle(kare) if canli else None
            if kutu:
                d["p"] = tahminci.olasilik(kirp(kare, kutu))
            if not canli:
                d["mesaj"], d["mesaj_renk"] = "Kamera görüntüsü yok · C ile kamera değiştir", KIRMIZI
            elif durum == "sonuc" and d["onay"] is None:
                d["mesaj"], d["mesaj_renk"] = "Ne yaptın?  1 = Taş   2 = Kağıt   3 = Makas", SARI
            else:
                d["mesaj"], d["mesaj_renk"] = "Yumruğunu kutuya koy, hazır olunca SPACE", YAZI

        elif durum == "sayim":
            rakam = int(np.ceil((bir_ani - simdi) / args.aralik)) + 1
            if rakam == 2 and son_bip != 2:
                bip(700)
                son_bip = 2
            if simdi >= bir_ani + IZLEME_BASI_MS / 1000:
                durum = "oyun"
            d["mesaj"], d["mesaj_renk"] = "Hazır ol... '1' de elini aç", YAZI

        if durum == "oyun":
            if son_bip != 1 and simdi >= bir_ani:
                bip(1300, 160)
                son_bip = 1
                if d["mod"] == "DURUST" and d["bilgisayar"] is None:
                    d["bilgisayar"], d["karar_ms"], d["neden"] = random.choice(sekiller), 0, "rastgele"
            # son islenen kareden bu yana gelen TUM kareleri isle (hic kare atlanmasin)
            for t_k, k in kam.aralik(max(son_islenen_t + 1e-6, bir_ani + IZLEME_BASI_MS / 1000), simdi + 1):
                son_islenen_t = t_k
                ms = int(round((t_k - bir_ani) * 1000))
                kirpik = kirp(k, kilit)
                p = tahminci.olasilik(kirpik)
                d["p"] = p
                d["gozlem"].append((ms, p))
                el_kareleri.append((ms, kirpik, k))
                d["baslangic_ms"] = olcer.ekle(ms, kirpik)
                if d["bilgisayar"] is None and d["mod"] == "HILE":
                    karar = karar_ver(ms, p, d["baslangic_ms"], sekiller, args.esik, args.tas_ms, args.son_karar_ms)
                    if karar:
                        tahmin, d["neden"] = karar
                        d["bilgisayar"], d["karar_ms"], d["karar_p"] = KAZANAN[tahmin], ms, p.copy()
                        if d["baslangic_ms"] is not None:
                            d["tepki_ms"] = ms - d["baslangic_ms"]
            d["mesaj"], d["mesaj_renk"] = "OYNA!", KIRMIZI

            if son_islenen_t and (son_islenen_t - bir_ani) * 1000 >= OYUN_SONU_MS:
                son = [p for m, p in d["gozlem"] if OYUNCU_PENCERE[0] <= m <= OYUNCU_PENCERE[1]]
                ort = np.mean(son, axis=0) if son else d["gozlem"][-1][1]
                d["model_okuma"] = sekiller[int(np.argmax(ort))]
                if d["bilgisayar"] is None:
                    d["bilgisayar"], d["karar_ms"], d["neden"] = random.choice(sekiller), OYUN_SONU_MS, "rastgele"
                b = "yok" if d["baslangic_ms"] is None else f"{d['baslangic_ms']:+d} ms"
                print(f"[{d['mod']}] hareket {b} | bilgisayar {d['bilgisayar']} (karar {d['karar_ms']:+d} ms, "
                      f"{d['neden']}) | model sonda {d['model_okuma']} gordu")
                durum = "sonuc"

        goster_kutu = kilit if durum in ("sayim", "oyun") else kutu
        cv2.imshow(pencere, ekran_ciz(d, kare, goster_kutu, durum, simdi, bir_ani, args.aralik, sekiller))

        tus = cv2.waitKey(1) & 0xFF
        if tus == 255 and bekleyen_tus is not None:
            tus = bekleyen_tus
        bekleyen_tus = None

        # ---------------- onay tuslari
        if durum == "sonuc" and d["onay"] is None and tus in (ord("1"), ord("2"), ord("3")):
            d["gercek"] = sekiller[tus - ord("1")]
            d["sonuc"] = sonuc_bul(d["bilgisayar"], d["gercek"])
            d["skor"][d["sonuc"]] += 1
            d["onay"] = "onay"
            el_kaydet("onay")
            print(f"   -> sen {d['gercek']} | sonuc {d['sonuc']}")
            continue

        if tus == ord("q"):
            if durum == "sonuc" and d["onay"] is None:
                el_kaydet(None)
            break
        elif tus == ord(" ") and durum in ("hazir", "sonuc") and canli and kutu:
            if durum == "sonuc" and d["onay"] is None:
                el_kaydet(None)                      # onaylanmadan gecildi
            el_sifirla()
            kilit = kutu
            bir_ani = simdi + 2 * args.aralik
            son_bip = 3
            son_islenen_t = 0.0
            olcer = HareketOlcer()
            el_kareleri = []
            bip(700)
            durum = "sayim"
        elif tus == ord("h") and durum in ("hazir", "sonuc"):
            d["mod"] = "DURUST" if d["mod"] == "HILE" else "HILE"
        elif tus == ord("r"):
            d["skor"] = {"bilgisayar": 0, "oyuncu": 0, "berabere": 0}
        elif tus == ord("c") and durum in ("hazir", "sonuc"):
            kam.kapat()
            d["kamera_no"] = (d["kamera_no"] + 1) % 5
            kam = KameraOkuyucu(d["kamera_no"])
            d["pozlama"] = kam.pozlama
        elif tus == ord("e") and durum in ("hazir", "sonuc"):
            d["pozlama"] = kam.pozlama_degistir()

    kam.kapat()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
