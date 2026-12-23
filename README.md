# Hiç Yenilmeyen Taş-Kağıt-Makas

Intro to Deep Learning dersi projesi. Kamera karşısındaki oyuncunun elini, parmaklar daha açılırken
tanıyıp kazanan hamleyi neredeyse aynı anda gösteren bir sistem.

**Araştırma sorusu:** El şekli tamamlanmadan, parmaklar açılmaya başladıktan kaç milisaniye sonra
doğru tahmin yapılabilir?

## Sonuçlar (özet)

| Deney | Sonuç |
|---|---|
| Test doğruluğu (atışa göre %20 test, 28 atış) | %99,5 |
| Parmaklar açılmaya başladıktan sonraki ilk 50 ms | %96 |
| Eski oturumla eğitip yeni oturumla test (`--test_atis 64-149`) | %82–93 |
| Canlı oyun, HİLE modu (onaylanan 22 el) | bilgisayar 22/22 kazandı, ortalama karar: hareketten 19 ms sonra |

Grafikler: `modeller/sonuc.png`, deney sonuçları: `modeller/deney_*/sonuc.json`.

## Kurulum

```
pip install -r requirements.txt
```

- PyTorch'un GPU (CUDA) sürümü için: https://pytorch.org (GPU yoksa CPU'da da çalışır).
- El bulma modeli (`hand_landmarker.task`) ilk çalıştırmada otomatik indirilir.

## Hızlı başlangıç

Eğitilmiş model repoda var (`modeller/model.pt`), direkt oynanabilir:

```
python oyun.py --kamera 0
```

- Yumruğunu kutuya koy, SPACE'e bas. 3-2-1 sayılır, "1"de elini aç.
- El bitince ne yaptığını söyle: **1** taş · **2** kağıt · **3** makas. **Q** çıkış.
- Gizli tuşlar: **H** HİLE/DÜRÜST mod · **R** skoru sıfırla · **C** kamera değiştir · **E** pozlama.
- Kamera açılmazsa `--kamera 1` dene.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `oyun.py` | Canlı oyun: HİLE modu (parmaklar açılırken tahmin) ve DÜRÜST mod (rastgele). Her el `oyun_kayitlari.csv`'ye yazılır |
| `kayit.py` | Webcam ile etiketli veri toplar ("1" anından 300 ms önce ile 700 ms sonrası arası) |
| `egit.py` | ResNet18 ile transfer learning, doğrulama setiyle epoch seçimi, zamana göre doğruluk grafikleri |
| `kamera_test.py` | Kameranın verdiği gerçek fps'i ölçer, en iyi ayarı kaydeder (`--izle`: saniye saniye fps) |
| `kirp_yenile.py` | Kırpıkları tam karelerden yeniden üretir (tam kareler repoda yok, sadece veri toplayan bilgisayarda) |
| `ortak.py` | Ortak parçalar: ayrı kanalda kamera okuma, el bulma (MediaPipe), avuç kutusu, hareket ölçümü, ekran çizimi |
| `grup.txt` | Grup üyeleri ve numaraları |

## Veri seti

```
veri/
  kareler/{tas,kagit,makas}/<kisi>_<atis>_<±ms>ms.jpg   # kırpılmış el, 224x224
  kayitlar.csv                                           # her karenin etiketi ve bilgileri
```

- 142 atış, 3388 kare: `kayit.py` ile her şekilden 40 atış + oyunda onaylanan 22 el.
- Etiket = klasör adı (taş / kağıt / makas). Elle etiketleme yok; şekli kayıt programı söyler.
- `kayitlar.csv` sütunları: `kisi, atis, sekil, dosya, ms` (bipten itibaren), `fps`,
  `kaynak` (kayit/oyun), `baslangic_ms` (parmakların açılmaya başladığı an).
- Kendi verini eklemek için: `python kayit.py --kamera 0 --kisi <isim>`

## Eğitim

```
python egit.py                      # oyun modeli: modeller/model.pt
python egit.py --test_atis 64-149   # genelleme deneyi (oyun modelini değiştirmez)
python egit.py --test_kisi <isim>   # hiç görmediği kişide test
```

- Veri atışlara göre bölünür (aynı atışın kareleri hep aynı tarafta kalır).
- Kağıt/makas atışlarında parmaklar açılmadan önceki kareler (aslında yumruk) eğitime alınmaz.

## Karar kuralı (HİLE modu)

- Kutu avuç içine göre çizilir (MediaPipe, kenar = avuç boyu × 3), SPACE anında kilitlenir.
  Eğitim kırpıkları da aynı kuralla üretilir.
- Parmak hareketinin başladığı an, her kare ~50 ms önceki kareyle karşılaştırılarak ölçülür.
- Hareket başladıysa: model kağıt/makas için %80 emin olunca karar verir (en geç 350 ms).
- Bipten 120 ms sonrasına kadar hareket yoksa: model açık el görüyorsa o şekil (el zaten açıktı),
  görmüyorsa TAŞ.
