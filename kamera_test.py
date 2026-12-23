"""
Kamerayi farkli pozlamalarla acip gercek fps'i ve goruntu parlakligini olcer.
Los isikta otomatik pozlama fps'i 20'ye dusurur; kisa sabit pozlama 30 fps'i korur ama
goruntu biraz kararir. 27+ fps veren en parlak ayari secer ve kaydeder.
kayit.py ve oyun.py bu ayari otomatik kullanir (modeller/kamera_ayari.json).

Kullanim:
  python kamera_test.py --kamera 1
Test sirasinda kameranin onunde normal oturdugun gibi dur (isik kare hizini etkiler).
"""

import argparse
import json
import os
import time

import cv2

from ortak import KameraOkuyucu, goruntu_var_mi, AYAR_YOL


def olc(no, pozlama, sure=3.0):
    kam = KameraOkuyucu(no, arka="dshow" if os.name == "nt" else None, istek_fps=30, mjpg=True,
                        pozlama=pozlama, sessiz=True)
    time.sleep(2.0)                      # kamera isinsin, pozlama otursun
    _, _, s0 = kam.son_kare()
    t0 = time.perf_counter()
    time.sleep(sure)
    _, kare, s1 = kam.son_kare()
    gercek = (s1 - s0) / (time.perf_counter() - t0)
    canli = goruntu_var_mi(kare)
    parlaklik = float(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY).mean()) if kare is not None else 0.0
    kam.kapat()
    return gercek, canli, parlaklik


def izle(no, sure=30):
    """FPS neden dusuyor? Ilk yari kamera tek basina, ikinci yari el takibi de calisirken
    saniye saniye gercek fps'i yazar."""
    from ortak import el_noktalari
    kam = KameraOkuyucu(no)
    time.sleep(1.0)
    print(f"{sure} sn olcum. Ilk {sure // 2} sn sadece kamera, sonra el takibi de calisacak.\n")
    print(f"{'sn':>4}  {'yuk':<12}{'kamera fps':>11}{'islem/sn':>10}")
    t0 = time.perf_counter()
    _, _, s_onceki = kam.son_kare()
    t_onceki, islem = t0, 0
    while True:
        simdi = time.perf_counter()
        yuk = simdi - t0 >= sure / 2
        if yuk:
            _, kare, _ = kam.son_kare()
            if kare is not None:
                el_noktalari(kare)
                islem += 1
        else:
            time.sleep(0.005)
        if simdi - t_onceki >= 1.0:
            _, _, s = kam.son_kare()
            print(f"{int(simdi - t0):>4}  {'el takibi' if yuk else 'yok':<12}"
                  f"{(s - s_onceki) / (simdi - t_onceki):>11.1f}{islem / (simdi - t_onceki):>10.1f}")
            s_onceki, t_onceki, islem = s, simdi, 0
        if simdi - t0 >= sure:
            break
    kam.kapat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--izle", action="store_true", help="fps'i 30 sn boyunca saniye saniye izle")
    args = ap.parse_args()
    if args.izle:
        izle(args.kamera)
        return
    pozlamalar = ["oto", -5, -6, -7]
    sonuclar = []
    print(f"Kamera {args.kamera} test ediliyor ({len(pozlamalar)} pozlama, ~{len(pozlamalar) * 5} sn).")
    print("Kameranin karsisinda normal oturdugun gibi dur.\n")
    print(f"{'pozlama':<10}{'gercek fps':>12}{'parlaklik':>12}  goruntu")
    for pz in pozlamalar:
        try:
            fps, canli, parlak = olc(args.kamera, pz)
        except Exception as e:
            print(f"{str(pz):<10}{'hata':>12}  {e}")
            continue
        print(f"{str(pz):<10}{fps:>12.1f}{parlak:>12.0f}  {'var' if canli else 'YOK'}")
        if canli:
            sonuclar.append((fps, parlak, pz))
    if not sonuclar:
        print("\nGoruntu veren ayar bulunamadi. --kamera numarasini kontrol edin.")
        return
    # oto 27+ fps veriyorsa oto; vermiyorsa 27+ fps veren sabit pozlamalarin en parlagi;
    # hicbiri yoksa en hizlisi
    hizli = [x for x in sonuclar if x[0] >= 27 and x[1] >= 40]
    oto = [x for x in hizli if x[2] == "oto"]
    if oto:
        fps, parlak, pz = oto[0]
    elif hizli:
        fps, parlak, pz = max(hizli, key=lambda x: x[1])
    else:
        fps, parlak, pz = max(sonuclar, key=lambda x: x[0])
    ayar = {"arka": "dshow", "fps": 30, "mjpg": True, "pozlama": pz, "olculen_fps": round(fps, 1)}
    os.makedirs("modeller", exist_ok=True)
    with open(AYAR_YOL, "w", encoding="utf-8") as fh:
        json.dump(ayar, fh, indent=2)
    print(f"\nSecilen: pozlama {pz}, {fps:.0f} fps  ->  {AYAR_YOL}")
    print("kayit.py ve oyun.py artik bu ayarla acilacak.")
    if fps < 27:
        print("Not: 27 fps'e ulasilamadi. Odayi aydinlatmak (lamba) fps'i artirir.")


if __name__ == "__main__":
    main()
