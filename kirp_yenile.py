"""
Eski atislarin kirpiklarini, oyunla AYNI kutu kuraliyla yeniden uretir.

Neden: ilk 30 atis ortadaki sabit kutuyla kirpilmisti, oyun ise kutuyu avuca gore kuruyor.
Model egitimde gordugunden farkli boyutta el gorunce sasiriyordu. Bu script veri/tam/ altindaki
tam karelerden kirpiklari bastan uretir, boylece egitim ve oyun ayni goruntuyu gorur.

- Her atista kutu, atisin ilk karelerindeki avuca gore kurulur ve atis boyunca sabit kalir
  (kayit.py ve oyun.py de kutuyu SPACE aninda kilitliyor).
- Eski kirpiklar silinmez: veri/kareler_eski/ klasorune kopyalanir (bir kere).
- Tam karesi olmayan satirlar (eski oyun elleri) veri setinden cikarilir, dosyalari
  veri/eski_oyun/ klasorune tasinir.

Kullanim:
  python kirp_yenile.py
"""

import os
import shutil

import cv2
import numpy as np

from ortak import (el_noktalari, avuc_kutusu, kutu_sinirla, kirp, baslangic_bul,
                   veri_oku, veri_yaz, MEDIAPIPE_VAR, MEDIAPIPE_NEDEN)

VERI = "veri"


def tam_yolu(s):
    ad = os.path.basename(s["dosya"])
    return os.path.join(VERI, "tam", f"{s['kisi']}_{int(s['atis']):03d}_{s['sekil']}", ad)


def atis_kutusu(kareler):
    """Atisin ilk karelerindeki avuc kutularinin ortalamasi (el bulunamazsa None)."""
    kutular = []
    for k in kareler[:8]:
        pts = el_noktalari(k)
        if pts is not None:
            kutular.append(avuc_kutusu(pts, k.shape))
        if len(kutular) >= 3:
            break
    if not kutular:
        return None
    return kutu_sinirla(*np.mean(kutular, axis=0), kareler[0].shape)


def main():
    if not MEDIAPIPE_VAR:
        print(f"El takibi calismiyor: {MEDIAPIPE_NEDEN}")
        return
    csv_yol = os.path.join(VERI, "kayitlar.csv")
    satirlar = veri_oku(csv_yol)

    yedek = os.path.join(VERI, "kareler_eski")
    if not os.path.exists(yedek):
        shutil.copytree(os.path.join(VERI, "kareler"), yedek)
        print(f"Eski kirpiklar yedeklendi: {yedek}")

    # atislara ayir
    atislar = {}
    for s in satirlar:
        atislar.setdefault((s["kisi"], s["atis"], s["sekil"]), []).append(s)

    kalan, cikan, el_yok = [], 0, 0
    for (kisi, atis, sekil), grup in sorted(atislar.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        grup.sort(key=lambda s: int(s["ms"]))
        yollar = [tam_yolu(s) for s in grup]
        if not all(os.path.exists(y) for y in yollar):
            # tam karesi yok (eski oyun elleri): veri setinden cikar
            hedef = os.path.join(VERI, "eski_oyun")
            os.makedirs(hedef, exist_ok=True)
            for s in grup:
                if os.path.exists(s["dosya"]):
                    shutil.move(s["dosya"], os.path.join(hedef, os.path.basename(s["dosya"])))
            cikan += 1
            continue
        tamlar = [cv2.imread(y) for y in yollar]
        kutu = atis_kutusu(tamlar)
        if kutu is None:
            el_yok += 1
            h, w = tamlar[0].shape[:2]
            kutu = kutu_sinirla(w / 2, h / 2, min(h, w) * 0.6, tamlar[0].shape)
        ms_kirpik = []
        for s, k in zip(grup, tamlar):
            kp = kirp(k, kutu)
            cv2.imwrite(s["dosya"], kp)
            ms_kirpik.append((int(s["ms"]), kp))
        baslangic, _ = baslangic_bul(ms_kirpik)
        for s in grup:
            s["baslangic_ms"] = "" if baslangic is None else baslangic
            s["kaynak"] = s.get("kaynak") or "kayit"
        kalan += grup
        b = "yok" if baslangic is None else f"{baslangic:+d} ms"
        print(f"{kisi} atis {atis:>3} {sekil:<6} {len(grup):>2} kare | kutu {kutu[2] - kutu[0]} px | hareket {b}")

    veri_yaz(csv_yol, kalan)
    print(f"\nBitti: {len(kalan)} kare yeniden kirpildi.")
    if cikan:
        print(f"{cikan} eski oyun eli veri setinden cikarildi (dosyalari veri/eski_oyun/ icinde).")
    if el_yok:
        print(f"{el_yok} atista el bulunamadi, ortadaki kutu kullanildi.")


if __name__ == "__main__":
    main()
