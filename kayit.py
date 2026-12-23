"""
Tas-Kagit-Makas veri toplama programi

Tuslar:
  SPACE : siradaki atisi baslat (3-2-1 geri sayim, "1" de elini ac)
  X     : son atisi sil (art arda basarsan bir oncekini de siler)
  C     : kamera degistir      E : pozlama degistir      Q : cikis

Kullanim:
  python kayit.py --kisi server --kamera 1
  python kayit.py --kisi ahmet --hedef 40 --kamera 1
"""

import argparse
import os
import random
import shutil
import time

import cv2
import numpy as np

from ortak import (ILK_ORTAM, SEKILLER, AD, RENK, KAM_W, KAM_H, ARKA, KART, KART2, YAZI, SOLUK, SARI,
                   YESIL, KIRMIZI, KameraOkuyucu, KutuTakip, Ekran, goruntu_var_mi, kirp,
                   baslangic_bul, veri_oku, veri_yaz, fps_renk, font, bip, MEDIAPIPE_VAR, MEDIAPIPE_NEDEN)

ONCE_MS = 300
SONRA_MS = 700
W, H = 1180, 620
KX, KY = 20, 72            # kamera goruntusunun ekrandaki yeri
PX = 680                   # sag panelin baslangici
PW = W - PX - 20


def sayilari_hesapla(satirlar, kisi):
    """Bu kisinin kayit.py ile topladigi atis sayilari (oyundan gelenler sayilmaz)."""
    atislar = {(int(s["atis"]), s["sekil"]) for s in satirlar
               if s["kisi"] == kisi and s.get("kaynak", "kayit") != "oyun"}
    sayi = {s: 0 for s in SEKILLER}
    for _, sekil in atislar:
        sayi[sekil] += 1
    son_no = max([int(s["atis"]) for s in satirlar if s["kisi"] == kisi], default=0)
    return sayi, son_no


def ekran_ciz(d, kare, kutu, durum, simdi, bir_ani, aralik):
    e = Ekran(W, H)

    # ---------------- ust cubuk
    e.yazi("Taş · Kağıt · Makas", (20, 14), 22, YAZI, kalin=True)
    e.yazi("veri toplama", (232, 22), 14, SOLUK)
    x = W - 20
    roz = [(f"el takibi {'açık' if MEDIAPIPE_VAR else 'kapalı'}", YESIL if MEDIAPIPE_VAR else KIRMIZI),
           (f"pozlama {d['pozlama']}", KART2), (f"{d['fps']} fps", fps_renk(d["fps"])),
           (f"kamera {d['kamera_no']}", KART2)]
    for metin, renk in roz:
        sol, ust, sag, alt = e.d.textbbox((0, 0), metin, font=font(13, True))
        x -= (sag - sol + 20)
        yr = (0, 0, 0) if renk in (YESIL, SARI) else YAZI
        e.rozet(metin, x, 18, renk, yr)
        x -= 8

    # ---------------- kamera
    e.kamera(kare, KX, KY)
    if kutu:
        renk = YESIL if durum == "hazir" else KIRMIZI
        e.kutu(kutu, KX, KY, renk)
    if durum == "sayim":
        rakam = max(2, int(np.ceil((bir_ani - simdi) / aralik)) + 1)
        e.yazi(str(rakam), (KX + KAM_W // 2, KY + 60), 72, YAZI, kalin=True, hiza="orta", golge=True)
    elif durum == "kayit":
        e.yazi("1 · AÇ!", (KX + KAM_W // 2, KY + 60), 64, KIRMIZI, kalin=True, hiza="orta", golge=True)

    # ---------------- mesaj + tuslar (kameranin alti)
    e.yazi(d["mesaj"], (KX, KY + KAM_H + 14), 16, d["mesaj_renk"], kalin=True)
    x = KX
    for t in ["SPACE  atış", "X  son atışı sil", "Q  çıkış"]:
        x = e.rozet(t, x, KY + KAM_H + 44, KART2, SOLUK, 12)

    # ---------------- sag panel: siradaki sekil
    y = KY
    e.kart(PX, y, PW, 104)
    e.yazi("SIRADAKİ ŞEKİL", (PX + 18, y + 12), 13, SOLUK, kalin=True)
    if d["hedef"]:
        e.kart(PX + 18, y + 36, PW - 36, 54, RENK[d["hedef"]], 12)
        e.yazi(AD[d["hedef"]], (PX + PW // 2, y + 63), 32, (255, 255, 255), kalin=True, hiza="orta")
    else:
        e.yazi("TAMAMLANDI ✓", (PX + PW // 2, y + 63), 30, YESIL, kalin=True, hiza="orta")

    # ---------------- ilerleme
    y += 116
    e.kart(PX, y, PW, 124)
    toplam = sum(d["sayi"].values())
    e.yazi(f"İLERLEME · {d['kisi']}", (PX + 18, y + 12), 13, SOLUK, kalin=True)
    e.yazi(f"{toplam}/{3 * d['hedef_sayi']}", (PX + PW - 18, y + 12), 13, SOLUK, kalin=True, hiza="sag")
    for i, s in enumerate(SEKILLER):
        yy = y + 46 + i * 27
        e.yazi(AD[s], (PX + 18, yy - 4), 15, YAZI, kalin=True)
        e.cubuk(PX + 110, yy, PW - 200, 12, d["sayi"][s] / d["hedef_sayi"], RENK[s])
        e.yazi(f"{d['sayi'][s]}/{d['hedef_sayi']}", (PX + PW - 18, yy - 4), 14, SOLUK, hiza="sag")

    # ---------------- son atis
    y += 136
    e.kart(PX, y, PW, KY + KAM_H - y)
    e.yazi("SON ATIŞ", (PX + 18, y + 12), 13, SOLUK, kalin=True)
    if d["son"]:
        s = d["son"]
        e.yazi(f"{AD[s['sekil']]}", (PX + 100, y + 9), 15, RENK[s["sekil"]], kalin=True)
        e.yazi(f"{s['kare']} kare", (PX + PW - 18, y + 12), 13, SOLUK, hiza="sag")
        for i, (ms, img) in enumerate(s["onizleme"]):
            px = PX + 18 + i * 88
            e.img.paste(img.resize((64, 64)), (px + 8, y + 36))
            e.yazi(f"{ms:+d} ms", (px + 40, y + 110), 11, SOLUK, hiza="orta")
        en = s["enerji"]
        if en:
            tepe = max(12.0, max(v for _, v in en))
            e.grafik(PX + 18, y + 124, PW - 36, 60, [(SOLUK, [(m, v / tepe) for m, v in en])],
                     [(0, YAZI, "bip"), (s["baslangic"], SARI, "hareket")], baslik="parmak hareketi")
        if s["uyari"]:
            e.yazi(s["uyari"], (PX + 18, y + 194), 13, SARI, kalin=True)
        else:
            b = s["baslangic"]
            e.yazi("hareket yok (taş)" if b is None else f"hareket başlangıcı: bipten {b:+d} ms",
                   (PX + 18, y + 194), 13, SOLUK)
    else:
        e.yazi("henüz atış yok", (PX + 18, y + 44), 14, SOLUK)
    return e.bitir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kisi", required=True)
    ap.add_argument("--ortam", default="", help="istege bagli not (kullanmak zorunlu degil)")
    ap.add_argument("--hedef", type=int, default=40, help="her sekil icin toplam atis sayisi")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--aralik", type=float, default=0.8, help="geri sayimda rakamlar arasi saniye")
    ap.add_argument("--klasor", default="veri")
    args = ap.parse_args()

    from PIL import Image
    kisi = args.kisi.lower().replace(" ", "_")
    kare_klasor = os.path.join(args.klasor, "kareler")
    tam_klasor = os.path.join(args.klasor, "tam")
    for s in SEKILLER:
        os.makedirs(os.path.join(kare_klasor, s), exist_ok=True)
    os.makedirs(tam_klasor, exist_ok=True)
    csv_yol = os.path.join(args.klasor, "kayitlar.csv")
    satirlar = veri_oku(csv_yol)
    ortam = args.ortam.lower().replace(" ", "_")
    sayi, atis_no = sayilari_hesapla(satirlar, kisi)

    def hedef_sec():
        kalan = [s for s in SEKILLER if sayi[s] < args.hedef]
        return random.choice(kalan) if kalan else None

    print("El takibi: ACIK" if MEDIAPIPE_VAR else f"El takibi: KAPALI ({MEDIAPIPE_NEDEN})")
    kam = KameraOkuyucu(args.kamera)
    takip = KutuTakip()

    d = {"kisi": kisi, "ortam": ortam, "sayi": sayi, "hedef_sayi": args.hedef, "hedef": hedef_sec(), "son": None,
         "kamera_no": args.kamera, "fps": 0, "pozlama": kam.pozlama, "mesaj": "", "mesaj_renk": YAZI}
    durum = "hazir"
    kutu = kilit = None
    bir_ani = 0.0
    son_bip = 0
    geri_al = []
    son_sayac = -1
    bekleyen_tus = None
    pencere = "Tas Kagit Makas - Veri Toplama"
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

        if durum == "hazir":
            kutu = takip.guncelle(kare) if canli else None
            if not canli:
                d["mesaj"], d["mesaj_renk"] = "Kamera görüntüsü yok · C ile kamera değiştir", KIRMIZI
            elif d["hedef"] is None:
                d["mesaj"], d["mesaj_renk"] = "Bu kişi için tüm atışlar tamam · Q ile çık", YESIL
            else:
                d["mesaj"], d["mesaj_renk"] = "Yumruğunu kutuya koy, hazır olunca SPACE", YAZI
        elif durum == "sayim":
            rakam = int(np.ceil((bir_ani - simdi) / args.aralik)) + 1
            if rakam == 2 and son_bip != 2:
                bip(700)
                son_bip = 2
            if simdi >= bir_ani:
                bip(1300, 160)
                durum = "kayit"
            d["mesaj"], d["mesaj_renk"] = f"{AD[d['hedef']]} yapacaksın · '1' de elini aç", RENK[d["hedef"]]
        elif durum == "kayit" and simdi >= bir_ani + SONRA_MS / 1000:
            # ------------------------------ kaydet
            kareler = kam.aralik(bir_ani - ONCE_MS / 1000, bir_ani + SONRA_MS / 1000)
            atis_no += 1
            sekil = d["hedef"]
            ms_kirpik = [(int(round((t - bir_ani) * 1000)), kirp(k, kilit)) for t, k in kareler]
            baslangic, enerji = baslangic_bul(ms_kirpik)
            tam_dir = os.path.join(tam_klasor, f"{kisi}_{atis_no:03d}_{sekil}")
            os.makedirs(tam_dir, exist_ok=True)
            dosyalar = [tam_dir]
            yeni = []
            for (ms, kirpik), (_, k) in zip(ms_kirpik, kareler):
                ad = f"{kisi}_{atis_no:03d}_{ms:+05d}ms.jpg"
                yol = os.path.join(kare_klasor, sekil, ad)
                cv2.imwrite(yol, kirpik)
                cv2.imwrite(os.path.join(tam_dir, ad), k)
                dosyalar.append(yol)
                yeni.append({"kisi": kisi, "ortam": ortam, "atis": atis_no, "sekil": sekil, "dosya": yol.replace("\\", "/"),
                             "ms": ms, "fps": kam.fps, "kaynak": "kayit",
                             "baslangic_ms": "" if baslangic is None else baslangic})
            satirlar += yeni
            veri_yaz(csv_yol, satirlar)
            sayi[sekil] += 1
            geri_al.append((atis_no, sekil, dosyalar))
            # kontrol: sekil ile hareket tutarli mi?
            uyari = ""
            if sekil != "tas" and baslangic is None:
                uyari = "Uyarı: parmak hareketi görülmedi · yanlışsa X ile sil"
            elif sekil == "tas" and baslangic is not None:
                uyari = "Uyarı: taşta el kıpırdadı · yanlışsa X ile sil"
            onizleme = []
            if ms_kirpik:
                for hedef_ms in (-100, 0, 100, 200, 400):
                    ms, kp = min(ms_kirpik, key=lambda m: abs(m[0] - hedef_ms))
                    onizleme.append((ms, Image.fromarray(cv2.cvtColor(cv2.resize(kp, (80, 80)), cv2.COLOR_BGR2RGB))))
            d["son"] = {"sekil": sekil, "kare": len(ms_kirpik), "onizleme": onizleme,
                        "enerji": enerji, "baslangic": baslangic, "uyari": uyari}
            d["hedef"] = hedef_sec()
            b = "yok" if baslangic is None else f"{baslangic:+d} ms"
            print(f"Atis {atis_no}: {sekil} | {len(yeni)} kare, {kam.fps} fps | hareket {b} "
                  f"| tas {sayi['tas']} kagit {sayi['kagit']} makas {sayi['makas']}" + (f" | {uyari}" if uyari else ""))
            durum = "hazir"

        goster_kutu = kilit if durum in ("sayim", "kayit") else kutu
        cv2.imshow(pencere, ekran_ciz(d, kare, goster_kutu, durum, simdi, bir_ani, args.aralik))

        tus = cv2.waitKey(1) & 0xFF
        if tus == 255 and bekleyen_tus is not None:
            tus = bekleyen_tus
        bekleyen_tus = None
        if tus == ord("q"):
            break
        elif tus == ord(" ") and durum == "hazir" and canli and d["hedef"] and kutu:
            kilit = kutu
            bir_ani = simdi + 2 * args.aralik
            son_bip = 3
            bip(700)
            durum = "sayim"
        elif tus == ord("x") and durum == "hazir" and geri_al:
            no, sekil, dosyalar = geri_al.pop()
            for p in dosyalar:
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                elif os.path.exists(p):
                    os.remove(p)
            satirlar = [s for s in satirlar if not (s["kisi"] == kisi and int(s["atis"]) == no)]
            veri_yaz(csv_yol, satirlar)
            sayi[sekil] -= 1
            d["son"] = None
            if d["hedef"] is None:
                d["hedef"] = hedef_sec()
            print(f"Atis {no} silindi ({sekil}).")
        elif tus == ord("c") and durum == "hazir":
            kam.kapat()
            d["kamera_no"] = (d["kamera_no"] + 1) % 5
            kam = KameraOkuyucu(d["kamera_no"])
            d["pozlama"] = kam.pozlama
        elif tus == ord("e") and durum == "hazir":
            d["pozlama"] = kam.pozlama_degistir()

    kam.kapat()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
