"""
kayit.py ve oyun.py'nin ortak kullandigi parcalar:
  - KameraOkuyucu : kamerayi ayri bir is parcaciginda okur; hic kare kacmaz, her karenin
                    zamani cekildigi anda kaydedilir.
  - El takibi     : MediaPipe ile el noktalarini bulur, kutuyu AVUC buyuklugune gore kurar
                    (parmaklar acik ya da kapali olsun kutu ayni boyda kalir) ve titremesin
                    diye yumusatir.
  - HareketOlcer  : kutudaki goruntu degisiminden parmaklarin kipirdamaya basladigi ani bulur.
  - Ekran         : modern arayuz cizimi (Turkce karakterli yazi tipi, kartlar, grafikler).
  - Veri dosyasi  : veri/kayitlar.csv okuma-yazma.
"""

import collections
import csv
import os
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEKILLER = ["tas", "kagit", "makas"]
AD = {"tas": "TAŞ", "kagit": "KAĞIT", "makas": "MAKAS"}
KAZANAN = {"tas": "kagit", "kagit": "makas", "makas": "tas"}   # x'i yenen hamle
KAM_W, KAM_H = 640, 480

# ================================================================== renkler (RGB)
ARKA = (15, 17, 21)
KART = (26, 29, 36)
KART2 = (35, 39, 51)
CIZGI = (55, 60, 75)
YAZI = (232, 234, 237)
SOLUK = (150, 156, 166)
SARI = (250, 204, 21)
YESIL = (34, 197, 94)
KIRMIZI = (239, 68, 68)
MAVI = (59, 130, 246)
RENK = {"tas": KIRMIZI, "kagit": YESIL, "makas": MAVI}

# ================================================================== kamera
POZLAMALAR = ["oto", -4, -5, -6, -7, -8]


class KameraOkuyucu:
    """Kamerayi arka planda okur. Son ~2 saniyenin karelerini zaman damgasiyla tutar."""

    def __init__(self, no, tampon_sn=2.0, arka=None, istek_fps=None, mjpg=None, pozlama=None, sessiz=False):
        ayar = kamera_ayari_oku()
        pozlama = ayar.get("pozlama", "oto") if pozlama is None else pozlama
        arka = arka or ayar.get("arka", "dshow")
        istek_fps = istek_fps or ayar.get("fps", 30)
        mjpg = ayar.get("mjpg", True) if mjpg is None else mjpg
        self.no, self.arka, self.istek_fps = no, arka, istek_fps
        api = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}.get(arka) if os.name == "nt" else None
        self.kam = cv2.VideoCapture(no, api) if api is not None else cv2.VideoCapture(no)
        if mjpg:
            self.kam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.kam.set(cv2.CAP_PROP_FRAME_WIDTH, KAM_W)
        self.kam.set(cv2.CAP_PROP_FRAME_HEIGHT, KAM_H)
        self.kam.set(cv2.CAP_PROP_FPS, istek_fps)
        self.bildirilen_fps = self.kam.get(cv2.CAP_PROP_FPS)
        self.kilit = threading.Lock()
        self.tampon = collections.deque(maxlen=int(tampon_sn * 90))
        self.son = (0.0, None)
        self.sayac = 0
        self.fps = 0
        self.pozlama_i = 0
        if pozlama in POZLAMALAR:
            self.pozlama_i = POZLAMALAR.index(pozlama)
            self._pozlama_uygula(pozlama)   # kamera eski ayari hatirlayabilir, her acilista uygula
        self._zamanlar = collections.deque(maxlen=120)
        self._calis = True
        self._is = threading.Thread(target=self._dongu, daemon=True)
        self._is.start()
        if not sessiz:
            print(f"Kamera {no} ({arka}, istenen {istek_fps} fps, MJPG {'acik' if mjpg else 'kapali'}): "
                  f"kameranin bildirdigi fps = {self.bildirilen_fps:.0f}")

    def _dongu(self):
        while self._calis:
            ok, kare = self.kam.read()
            t = time.perf_counter()
            if not ok or kare is None:
                time.sleep(0.01)
                continue
            kare = cv2.resize(cv2.flip(kare, 1), (KAM_W, KAM_H))
            with self.kilit:
                self.son = (t, kare)
                self.tampon.append((t, kare))
                self.sayac += 1
                self._zamanlar.append(t)
                self.fps = sum(1 for z in self._zamanlar if t - z <= 1.0)

    def son_kare(self):
        with self.kilit:
            return self.son[0], self.son[1], self.sayac

    def aralik(self, t1, t2):
        with self.kilit:
            return [(t, k) for t, k in self.tampon if t1 <= t <= t2]

    def _pozlama_uygula(self, deger):
        """oto = kamera kendi ayarlar (loş ışıkta fps düşer); -5, -6... = sabit, kısa pozlama."""
        if deger == "oto":
            self.kam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        else:
            self.kam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.kam.set(cv2.CAP_PROP_EXPOSURE, deger)

    def pozlama_degistir(self):
        self.pozlama_i = (self.pozlama_i + 1) % len(POZLAMALAR)
        deger = POZLAMALAR[self.pozlama_i]
        with self.kilit:
            self._pozlama_uygula(deger)
        return deger

    @property
    def pozlama(self):
        return POZLAMALAR[self.pozlama_i]

    def kapat(self):
        self._calis = False
        self._is.join(timeout=1)
        self.kam.release()


AYAR_YOL = os.path.join("modeller", "kamera_ayari.json")


def kamera_ayari_oku():
    """kamera_test.py'nin buldugu en iyi ayar (varsa)."""
    try:
        import json
        with open(AYAR_YOL, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def goruntu_var_mi(kare):
    return kare is not None and cv2.resize(kare, (64, 48)).std() > 6


# ================================================================== el takibi
MODEL_URL = ("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
             "resolve/main/hand_landmarker.task")
MODEL_YOL = os.path.join("modeller", "hand_landmarker.task")
_landmarker = None
_son_ts = 0
MEDIAPIPE_VAR = False
MEDIAPIPE_NEDEN = ""
try:
    import mediapipe as mp
    if not os.path.exists(MODEL_YOL):
        import urllib.request
        os.makedirs("modeller", exist_ok=True)
        print("El bulma modeli indiriliyor (bir kere, ~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_YOL + ".part")
        os.replace(MODEL_YOL + ".part", MODEL_YOL)
    _landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_YOL),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1, min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
    MEDIAPIPE_VAR = True
except Exception as e:
    MEDIAPIPE_NEDEN = f"{type(e).__name__}: {e}"


def el_noktalari(kare):
    """Elin 21 noktasini piksel olarak dondurur (numpy 21x2). Bulamazsa None."""
    global _son_ts
    if not MEDIAPIPE_VAR or kare is None:
        return None
    h, w = kare.shape[:2]
    goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    ts = max(int(time.perf_counter() * 1000), _son_ts + 1)
    _son_ts = ts
    sonuc = _landmarker.detect_for_video(goruntu, ts)
    if not sonuc.hand_landmarks:
        return None
    return np.array([[p.x * w, p.y * h] for p in sonuc.hand_landmarks[0]], np.float32)


AVUC_CARPAN = 3.0   # kutu kenari = avuc boyu x bu sayi (egitim ve oyunda ayni)


def avuc_kutusu(pts, shape, carpan=AVUC_CARPAN):
    """Kutuyu AVUCA gore kurar: merkez = avuc ortasi, boy = avuc buyuklugu x carpan.
    Avuc (bilek + parmak kokleri) parmaklar acilip kapaninca degismez, kutu da degismez."""
    avuc = pts[[0, 5, 9, 13, 17]]
    merkez = avuc.mean(0)
    boy = max(np.linalg.norm(pts[0] - pts[9]), np.linalg.norm(pts[5] - pts[17]) * 1.3)
    return merkez[0], merkez[1], boy * carpan


def kutu_sinirla(cx, cy, kenar, shape):
    h, w = shape[:2]
    kenar = float(np.clip(kenar, 120, min(h, w)))
    x1 = int(np.clip(cx - kenar / 2, 0, w - kenar))
    y1 = int(np.clip(cy - kenar / 2, 0, h - kenar))
    return x1, y1, int(x1 + kenar), int(y1 + kenar)


class KutuTakip:
    """Eli takip eden, titremeyen kare kutu. El kaybolursa bir sure son yerde kalir,
    sonra ortadaki sabit kutuya doner."""

    def __init__(self, yumusatma=0.35):
        self.a = yumusatma
        self.durum = None        # (cx, cy, kenar)
        self.kayip = 0
        self.el_var = False

    def guncelle(self, kare):
        pts = el_noktalari(kare)
        if pts is not None:
            yeni = avuc_kutusu(pts, kare.shape)
            if self.durum is None:
                self.durum = yeni
            else:
                self.durum = tuple(self.a * n + (1 - self.a) * o for n, o in zip(yeni, self.durum))
            self.kayip = 0
            self.el_var = True
        else:
            self.kayip += 1
            self.el_var = False
            if self.kayip > 15:
                self.durum = None
        if self.durum is None:
            h, w = kare.shape[:2]
            return kutu_sinirla(w / 2, h / 2, min(h, w) * 0.6, kare.shape)
        return kutu_sinirla(*self.durum, kare.shape)


def kirp(kare, kutu, boyut=224):
    x1, y1, x2, y2 = kutu
    return cv2.resize(kare[y1:y2, x1:x2], (boyut, boyut))


# ================================================================== hareket baslangici
HAREKET_ESIK = 3.0   # gercek veride: tas hep 0-2, parmak acilinca 4-25


def hareket_enerjisi(onceki, simdiki):
    """Iki kirpik arasindaki ortalama degisim (0-255). Kucuk boyda ve bulaniklastirilmis
    goruntuyle hesaplanir ki kamera kumlanmasi sayilmasin."""
    def hazirla(k):
        g = cv2.cvtColor(cv2.resize(k, (64, 64)), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
    return float(np.abs(hazirla(simdiki) - hazirla(onceki)).mean())


HAREKET_ARALIK_MS = 45   # bu kadar onceki kareyle karsilastir (20 ve 30 fps'te ayni olcek)


def _hareket_hazirla(k):
    g = cv2.cvtColor(cv2.resize(k, (64, 64)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


class HareketOlcer:
    """Kirpikleri sirayla alir, parmaklarin kipirdamaya basladigi ani (ms) bulur.
    Her kare ~50 ms onceki kareyle karsilastirilir; boylece olcum kamera fps'ine bagli olmaz."""

    def __init__(self, esik=HAREKET_ESIK):
        self.esik = esik
        self.gecmis = []         # (ms, hazir goruntu)
        self.taban = []
        self.enerjiler = []      # (ms, enerji)
        self.baslangic_ms = None

    def ekle(self, ms, kirpik):
        g = _hareket_hazirla(kirpik)
        onceki = None
        for m, h in reversed(self.gecmis):
            if ms - m >= HAREKET_ARALIK_MS:
                onceki = h
                break
        self.gecmis.append((ms, g))
        if len(self.gecmis) > 20:
            self.gecmis.pop(0)
        if onceki is None:
            return self.baslangic_ms
        e = float(np.abs(g - onceki).mean())
        self.enerjiler.append((ms, e))
        if len(self.taban) < 3:
            self.taban.append(e)
        esik = max(self.esik, 2.5 * float(np.mean(self.taban)) + 1.0)
        if self.baslangic_ms is None and len(self.taban) >= 2 and e >= esik:
            self.baslangic_ms = ms
        return self.baslangic_ms


def baslangic_bul(ms_kirpik):
    """[(ms, kirpik), ...] listesinden hareket baslangicini bulur (kayit sonrasi kullanim)."""
    h = HareketOlcer()
    for ms, k in sorted(ms_kirpik, key=lambda x: x[0]):
        h.ekle(ms, k)
    return h.baslangic_ms, h.enerjiler


# ================================================================== veri dosyasi
VERI_ALANLAR = ["kisi", "atis", "sekil", "dosya", "ms", "fps", "kaynak", "baslangic_ms", "ortam"]
ILK_ORTAM = "oda1"   # ortam yazilmamis eski kayitlar


def veri_oku(yol):
    if not os.path.exists(yol):
        return []
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def veri_yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=VERI_ALANLAR, restval="", extrasaction="ignore")
        y.writeheader()
        y.writerows(satirlar)


# ================================================================== ekran (arayuz)
_FONT_ADAYLARI = {
    False: ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}
_font_onbellek = {}


def font(boy, kalin=False):
    anahtar = (boy, kalin)
    if anahtar not in _font_onbellek:
        f = None
        for yol in _FONT_ADAYLARI[kalin]:
            if os.path.exists(yol):
                f = ImageFont.truetype(yol, boy)
                break
        _font_onbellek[anahtar] = f or ImageFont.load_default()
    return _font_onbellek[anahtar]


class Ekran:
    """Bir kareyi PIL ile cizer. Kullanim: e = Ekran(w, h); ... ; cv2.imshow(.., e.bitir())"""

    def __init__(self, w, h):
        self.img = Image.new("RGB", (w, h), ARKA)
        self.d = ImageDraw.Draw(self.img)

    def kamera(self, kare_bgr, x, y):
        self.img.paste(Image.fromarray(cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2RGB)), (x, y))

    def kart(self, x, y, w, h, renk=KART, yaricap=14, kenar=None):
        self.d.rounded_rectangle([x, y, x + w, y + h], yaricap, fill=renk, outline=kenar,
                                 width=2 if kenar else 0)

    def yazi(self, metin, xy, boy=16, renk=YAZI, kalin=False, hiza="sol", golge=False):
        f = font(boy, kalin)
        x, y = xy
        if hiza != "sol":
            sol, ust, sag, alt = self.d.textbbox((0, 0), metin, font=f)
            gen = sag - sol
            x = x - gen // 2 if hiza == "orta" else x - gen
            y = y - (alt + ust) // 2 if hiza == "orta" else y
        if golge:
            self.d.text((x + 2, y + 2), metin, font=f, fill=(0, 0, 0))
        self.d.text((x, y), metin, font=f, fill=renk)

    def cubuk(self, x, y, w, h, oran, renk):
        self.d.rounded_rectangle([x, y, x + w, y + h], h // 2, fill=KART2)
        if oran > 0:
            self.d.rounded_rectangle([x, y, x + max(h, int(w * min(oran, 1))), y + h], h // 2, fill=renk)

    def rozet(self, metin, x, y, renk=KART2, yazi_renk=YAZI, boy=13):
        f = font(boy, True)
        sol, ust, sag, alt = self.d.textbbox((0, 0), metin, font=f)
        w, h = sag - sol + 20, alt - ust + 12
        self.d.rounded_rectangle([x, y, x + w, y + h], h // 2, fill=renk)
        self.d.text((x + 10, y + 6 - ust), metin, font=f, fill=yazi_renk)
        return x + w + 8

    def kutu(self, kutu, x0, y0, renk, kalinlik=3):
        x1, y1, x2, y2 = kutu
        self.d.rounded_rectangle([x0 + x1, y0 + y1, x0 + x2, y0 + y2], 12, outline=renk, width=kalinlik)

    def grafik(self, x, y, w, h, seriler, isaretler=(), x_aralik=(-300, 700), y_aralik=(0, 1),
               baslik=None):
        """seriler: [(renk, [(x, y), ...]), ...]; isaretler: [(x_degeri, renk, etiket), ...]"""
        self.d.rounded_rectangle([x, y, x + w, y + h], 10, fill=KART2)
        px, py, pw, ph = x + 8, y + 8, w - 16, h - 26
        x0, x1 = x_aralik
        y0, y1 = y_aralik

        def nokta(a, b):
            return (px + (a - x0) / (x1 - x0) * pw, py + ph - (b - y0) / (y1 - y0) * ph)

        for t in range(x0, x1 + 1, 100):
            gx = nokta(t, 0)[0]
            self.d.line([gx, py, gx, py + ph], fill=CIZGI, width=1)
            if t % 200 == 0 or t == 0:
                self.yazi(f"{t:+d}" if t else "0", (gx, py + ph + 10), 10, SOLUK, hiza="orta")
        for renk, noktalar in seriler:
            n = [nokta(a, b) for a, b in noktalar if x0 <= a <= x1]
            if len(n) >= 2:
                self.d.line(n, fill=renk, width=3, joint="curve")
        etiket_x = []                      # ust uste binmesin: yakin etiketi bir satir asagi al
        for deger, renk, etiket in isaretler:
            if deger is None or not (x0 <= deger <= x1):
                continue
            gx = nokta(deger, 0)[0]
            self.d.line([gx, py, gx, py + ph], fill=renk, width=2)
            if etiket:
                satir = sum(1 for ex in etiket_x if abs(ex - gx) < 55)
                self.yazi(etiket, (gx + 4, py + 2 + 13 * satir), 10, renk, kalin=True)
                etiket_x.append(gx)
        if baslik:
            self.yazi(baslik, (x + w - 10, y + 6), 10, SOLUK, hiza="sag")

    def bitir(self):
        return cv2.cvtColor(np.asarray(self.img), cv2.COLOR_RGB2BGR)


def fps_renk(fps):
    return YESIL if fps >= 28 else SARI if fps >= 18 else KIRMIZI


# ================================================================== ses
def bip(frekans=700, sure=120):
    def _cal():
        try:
            import winsound
            winsound.Beep(frekans, sure)
        except Exception:
            pass
    threading.Thread(target=_cal, daemon=True).start()
