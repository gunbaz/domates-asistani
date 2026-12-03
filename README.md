# 🍅 Domates Hastalık Asistanı — yerel, kaynak gösteren, Türkçe

Çiftçinin çektiği yaprak fotoğrafından hastalığı tahmin eden ve **T.C. Tarım ve Orman Bakanlığı'nın resmi teknik
talimatlarına dayanarak**, kaynak numaralı Türkçe öneri veren bir asistan. Her şey bir Mac'te (Apple Silicon, 16 GB)
**internetsiz** çalışır.

<img src="docs/demo.jpg" alt="Demo: tarla fotoğrafından mildiyö teşhisi, dikkat haritası ve kaynaklı cevap" width="760">

```mermaid
flowchart LR
    A[📷 Yaprak fotoğrafı] --> B[DINOv2 ViT-S/14<br/>sınıflandırıcı]
    B --> C{kNN + negatif banka<br/>domates yaprağı mı?}
    C -- hayır --> X[Teşhis yok:<br/>yeniden çek]
    C -- evet --> D[Teşhis + güven<br/>+ dikkat haritası]
    N[✍️ Not / soru] --> E
    D --> E[Karma arama<br/>e5 + BM25 + ürün filtresi]
    P[(4 TAGEM teknik<br/>talimatı, 435 sayfa)] --> E
    P --> T[(İlaç ekleri →<br/>170 satırlık tablo)]
    E --> RR[4B ile yeniden sıralama<br/>fotoğrafsız sorularda]
    RR --> L[Yerel dil modeli<br/>Gemma 3, MLX]
    L --> R[Kaynak numaralı<br/>Türkçe cevap]
    D --> T
    T --> R2[İlaç / doz / hasat aralığı<br/>tablodan, olduğu gibi]
```

**Temel tasarım kararı:** Her bilgiyi en güvenilir kaynağı üretir. Teşhisi ölçülmüş bir görüntü modeli, ilaç ve dozu
resmi tablodan birebir aktarılan veri, açıklamayı ise sadece getirilen kaynaklara dayanan ve kaynak gösteren dil modeli
üretir. Dil modeli hiçbir zaman ilaç adı veya doz yazmaz.

## Öne çıkanlar

| Bileşen | Sonuç |
|---|---|
| Laboratuvar→tarla farkı | Sadece laboratuvar fotoğraflarıyla eğitilen model tarlada **%99,6 → %31,8**'e çöküyor |
| Tarla doğruluğu (5 katlı CV) | Karma eğitim + DINOv2 ile **%68,7 ± 3,9** (ilk 3: **%90,0**), laboratuvar %98,2 korunuyor |
| Güvenle cevap verme | %70 güven eşiğinde tarla fotoğraflarının %60'ına cevap, bunların **%83'ü doğru** |
| "Domates değil" tespiti | Sıradan fotoğrafların **%92'si**, tarladaki başka bitkilerin **%74'ü** reddediliyor; tarla domatesinin %91'i kabul |
| İlaç/doz bilgisi | PDF eklerinden koordinat tabanlı tablo çıkarımı: **170 satır, 170/170 sayfada doğrulandı**; dil modeline doz yazdırılmıyor |
| Arama (RAG) | Ayarda kullanılmayan test setlerinde (80 + 40 soru) Hit@3 **0,60 → 0,75**; sadece belirti anlatılan sorularda yeniden sıralamayla 0,32 → **0,48–0,55** (istatistiksel olarak anlamlı) |
| Cevap sadakati | 60 test durumunda 4B'nin cevaplarındaki **165 sayının tamamı** kaynaklarda geçiyor; maddelerin **%96'sı** kaynak numaralı |
| Damıtma (4B → 1B) | LoRA ile 1B'nin atıf oranı **%1 → %97**, geçersiz atıf 0; atıf doğruluğu öğretmenin biraz gerisinde; **~2,7× hızlı** |
| Güvenlik | Kaynak yoksa dil modeli çağrılmıyor; belgelerde olmayan hastalıkta teşhis başka hastalığa kaydırılmıyor |
| Hız (Apple M6, 16 GB) | Sınıflandırıcı **9,5 ms**, arama **5 ms**, uçtan uca cevap **3,5 sn** (1B+LoRA) / **10,9 sn** (4B) |

## 1. Görüntü sınıflandırma

**Veri:** PlantVillage (18.160 laboratuvar fotoğrafı, 10 sınıf) + PlantDoc (742 benzersiz tarla fotoğrafı; MD5 ile
kopyalar ayıklandı, çelişkili etiketli 1 kopya atıldı).

**Bulgu 1 — laboratuvar başarısı yanıltıcı.** EfficientNet-B0, PlantVillage test setinde %99,6 doğruluk alıyor; aynı
model gerçek tarla fotoğraflarında %31,8'e düşüyor ve neredeyse her şeye "yanıklık" diyor, sağlıklı yaprağı %1,6
oranında tanıyor. Güven skoru da işe yaramıyor (%80+ güvenli tahminlerin yarısı yanlış).

**Bulgu 2 — az sayıda tarla fotoğrafı çok şey değiştiriyor.** Her eğitim adımında örneklerin %30'u tarla fotoğrafı
olacak şekilde ağırlıklı örnekleme + güçlü veri artırma. Değerlendirme: PlantDoc üzerinde sınıf oranlı 5 katlı çapraz
doğrulama (her katta model sıfırdan eğitilir, test katına bakılarak model seçilmez).

| Model | Tarla doğruluğu | İlk 3 | Macro F1 | Laboratuvar |
|---|---|---|---|---|
| EfficientNet-B0, sadece laboratuvar | 31,8 ± 2,1 | 60,4 | 21,5 | 99,6 |
| EfficientNet-B0, karma | 59,9 ± 4,3 | 85,5 | 57,6 | 98,5 |
| **DINOv2 ViT-S/14, karma** | **68,7 ± 3,9** | **90,0** | **67,4** | 98,2 |

DINOv2 beş katın beşinde de EfficientNet'i geçiyor (kat başına +3,4 / +10,1 / +14,2 / +5,4 / +10,8 puan).
ConvNeXt-T, Apple GPU'sunda (MPS) adım başına ~9× yavaş olduğu için elendi.

Sınıf bazında (tarla, DINOv2): mildiyö %89, TYLCV %87, septorya %74, sağlıklı %71, erken yanıklık %66, yaprak küfü
%58, mozaik %54, bakteriyel leke %45. Kırmızı örümcek (2 foto) ve hedef leke (0 foto) için tarla verisi yok.

**Açıklanabilirlik:** ViT'nin son katmanında CLS token'ın görüntü yamalarına dikkati ısı haritası olarak gösterilir
(`predict.py --explain`, demoda "Modelin baktığı yer"). Aşağıda mildiyö teşhisinde model, yaprağın sağlıklı yeşil
kısmına ve arka plana değil, kahverengileşmiş lekeye odaklanıyor. Kanıt değil, sezgi aracıdır.

<img src="docs/dikkat_mildiyo.jpg" width="260" alt="Mildiyö teşhisinde dikkat haritası">

## 2. "Bu bir domates yaprağı mı?" (dağılım dışı tespit)

Yeniden eğitim gerektirmeyen kNN yöntemi: fotoğrafın özellik vektörü, 13.452 eğitim fotoğrafının vektörüyle
karşılaştırılır (en yakın 5'in ortalama kosinüs benzerliği). Eşik, **tarla** domates fotoğraflarının %95'i kabul
edilecek şekilde seçildi — laboratuvara göre seçilseydi (0,90 yerine 0,64) gerçek tarla fotoğraflarının çoğu
reddedilecekti.

Sadece kNN, başka bitkilerin yapraklarını ayıramıyordu. Bu yüzden ikinci bir **negatif banka** eklendi: 3.573
domates dışı yaprak (PlantVillage elma/kiraz/çilek/kabak/mısır + PlantDoc'un domates dışı *eğitim* fotoğrafları;
test setiyle çakışan 8 kopya çıkarıldı). Kural: domates bankasına benzerlik − negatif bankaya benzerlik < marj
ise reddet. Marj da tarla domatesinin %95'ini kabul edecek şekilde seçildi.

| Yabancı set | n | AUROC MSP | AUROC kNN | Geçen: kNN | Geçen: kNN + negatif |
|---|---|---|---|---|---|
| Sıradan fotoğraflar (Imagenette) | 600 | 0,984 | **1,000** | %8 | **%8** |
| Tarlada başka bitkiler (PlantDoc, 19 sınıf) | 167 | 0,848 | 0,985 | %88 | **%26** |
| Biber + patates (negatif bankada **olmayan** bitkiler) | 600 | 0,866 | 0,950 | %99 | **%78** |
| *Domates kabulü — laboratuvar / tarla* | | | | *%100 / %94,9* | *%100 / %91,1* |

- kNN her sette softmax güveninden (MSP) daha iyi ayırıyor; alakasız fotoğrafları neredeyse tamamen reddediyor.
- Negatif banka, tarladaki başka bitkileri %88'den %26'ya indiriyor; bedeli tarla domatesinin %4'ünün daha reddedilmesi.
- **Sınır:** biber ve patates domatesle aynı familyada (Solanaceae) ve aynı laboratuvar zemininde çekilmiş; bankada
  olmayan bu bitkilerin %78'i hâlâ geçiyor. PlantDoc sonucu, negatif bankanın aynı veri kaynağından gelmesi
  nedeniyle iyimser olabilir.

## 3. Resmi kaynaklardan bilgi: arama (RAG) ve ilaç tablosu

**Kaynaklar:** TAGEM'in 4 teknik talimatı (Açık Alan Domates ve Örtüaltı Entegre Mücadele, Sebze Hastalıkları ve
Sebze Zararlıları Zirai Mücadele; toplam 435 sayfa) → 1.204 parça (~900 karakter, 150 karakter örtüşme; önsöz ve
ilaç ekleri hariç).

### 3a. İlaç tablosu: doz bilgisi dil modelinden değil, tablodan

Bulgu: Zirai Mücadele kitapları doz vermiyor ("Bakanlığın veri tabanına bakınız"); dozlar Entegre Mücadele
talimatlarının **eklerindeki tablolarda**. Düz metin çıkarımı bu tabloları hücre hücre dağıtıyor ve dozu yanlış
satıra kaydırma riski taşıyor. Bu yüzden `extract_pesticides.py`, kelimeleri **sayfa koordinatlarıyla** alıp sütun
(x) ve satır (y) konumuna göre yeniden kuruyor (iki farklı tablo düzeni, filigran harfleri, alt satıra taşan
hücreler, tablo içi alt başlıklar ve "sadece hıyar için" gibi ürün kısıtları ele alınıyor).

- **170 ilaç satırı** (etken madde, formülasyon, doz, hasat öncesi bekleme süresi, etki grubu, güvenli/kontrollü),
  domates için geçerli olanlar; **170/170** satırın etken madde ve dozu PDF'in aynı sayfasında doğrulandı.
- Teşhis edilen hastalığın tablosu cevabın altına **olduğu gibi** eklenir; dil modeline ilaç adı/doz yazdırılmaz.
- Virüs hastalıklarında "ilacı yoktur" uyarısı + vektör (beyazsinek) tablosu; tabloda olmayan hastalıklarda
  güncel veri tabanına yönlendirme.

### 3b. Arama

İki soru seti: **geliştirme** (24 soru; yöntem seçimi ve ince ayar bununla yapıldı) ve **test** (önce 40, sonra 80
soruya genişletildi; ayar için hiç kullanılmadı; 44'ü sadece belirti anlatıyor). Aşağıdaki tablo ilk 40 soruluk test
sürümüyle yöntem seçimi sırasında alındı; son rakamlar 80 soruluk setle, güven aralıklarıyla en altta. İsabet: getirilen parçanın bölüm başlığında veya
başında doğru konunun geçmesi. Embedding: `multilingual-e5-small`.

| Yöntem | Geliştirme Hit@3 / MRR | **Test Hit@1** | **Test Hit@3** | **Test MRR** | Test Hit@3 belirti / ad |
|---|---|---|---|---|---|
| Kelime (BM25) | 0,62 / 0,51 | 0,45 | 0,57 | 0,52 | 0,32 / 0,89 |
| Anlam (embedding) | 0,62 / 0,60 | 0,40 | 0,50 | 0,46 | 0,23 / 0,83 |
| Karma (RRF) | 0,75 / 0,66 | 0,50 | 0,57 | 0,55 | 0,32 / 0,89 |
| **Karma + ürün filtresi** (kullanılan) | 0,75 / 0,68 | **0,55** | **0,60** | **0,60** | **0,36 / 0,89** |
| + dil modeliyle sorgu genişletme (kapalı liste) | 0,75 / 0,75 | 0,55 | 0,68 | 0,62 | 0,50 / 0,89 |
| **+ Gemma 4B ile yeniden sıralama** (4B modunda, fotoğrafsız sorular) | 0,83 / 0,69 | **0,60** | **0,68** | **0,66** | **0,55** / 0,83 |
| + Gemma 1B ile yeniden sıralama | 0,71 / 0,57 | 0,35 | 0,55 | 0,48 | 0,36 / 0,78 |
| BGE-M3 (568M) karma + ürün filtresi, yeniden sıralamasız | 0,71 / 0,66 | 0,47 | 0,68 | 0,58 | 0,45 / 0,94 |

**Dürüst okuma:**
- Geliştirme setindeki Hit@3 = 0,75, yeni test setinde **0,60**'a düştü: ayar yapılan küçük set iyimser sonuç veriyor.
  Raporlanması gereken rakam test setindeki.
- Hastalık/zararlı adı içeren sorularda arama güçlü (0,89); **sadece belirti anlatılan sorular zayıf (0,36)**. Asistanın
  ana akışında teşhis fotoğraftan geldiği için arama hastalık adıyla ve hastalık filtresiyle yapılıyor; zayıflık,
  fotoğrafsız ve sadece belirtiyle sorulan sorularda.
- **Sorgu genişletme** (Gemma 4B belirtilerden olası konuyu seçer, orijinal ve genişletilmiş arama birleştirilir):
  serbest ad üretiminde model "Septoria leaf spot, Botrytis"i ezbere tekrarlıyor ve "kırmızı örümcek virüsü" gibi
  olmayan adlar uyduruyordu (geliştirme Hit@3 0,67, daha kötü). Belgelerdeki 21 konudan **seçtirince** test setinde
  Hit@3 0,60 → 0,68 oldu; ancak modelin seçimi belirti sorularında 22'den sadece 3'ünde doğru. Kazanç doğru teşhisten
  değil, sorguya hastalık terimleri eklenip genel bölümlerin geri itilmesinden geliyor gibi ve 40 soruda 3 soruluk fark.
  Her soruya ~1 sn eklediği ve nedeni tam anlaşılmadığı için **varsayılan yapılmadı** (`eval_retrieval.py
  --expand-llm`). Bulgu: küçük dil modelleri bu alanda teşhis koyamıyor; sistem teşhisi onlara bırakmıyor.
- **Yeniden sıralama** (aday metni okutup "üreticinin sorunuyla ilgili mi?" sorusunun Evet/Hayır olasılık farkı):
  ezberden ad üretmek yerine verilen metni değerlendirmek küçük modeller için çok daha kolay. Yöntem ve ölçüt (Hit@3)
  test setine bakmadan geliştirme setinde seçildi; test setinde belirti sorularında **0,36 → 0,55**, genel Hit@3
  0,60 → 0,68, MRR 0,60 → 0,66 (ad içeren sorularda bir soru kaybı). 10 aday 4B ile ~1,6 sn sürüyor ve asistanın zaten
  yüklü modelini kullanıyor. 1B ile ise sonucu kötüleştirdiği için hızlı modda kapalı. (Gemma'nın 262 bin kelimelik
  çıktı katmanı her çağrıda ~300 MB tensör üretip MLX önbelleğinde birikerek süreci bellek yetersizliğinden
  öldürüyordu; her skordan sonra önbellek boşaltılıyor.)
- **BGE-M3** (5× büyük embedding): test setinde Hit@3 0,68 ama Hit@1/MRR daha düşük, geliştirme setinde daha kötü;
  tutarlı kazanç yok → varsayılan küçük ve hızlı `multilingual-e5-small`.

**80 soruluk test seti, %95 bootstrap güven aralıklarıyla (son rakamlar):**

| | Hit@3 | Belirti soruları (44) | Ad içeren sorular (36) |
|---|---|---|---|
| Karma + ürün filtresi | 0,60 [0,49–0,70] | 0,32 [0,18–0,45] | 0,94 [0,86–1,00] |
| + Gemma 4B ile yeniden sıralama | 0,66 [0,56–0,76] | **0,48** [0,34–0,61] | 0,89 [0,78–0,97] |
| Fark (eşleştirilmiş bootstrap) | +0,06 [−0,03, +0,15] | **+0,16 [+0,02, +0,30]** | −0,06 [−0,14, 0,00] |

Yeniden sıralama belirti sorularında istatistiksel olarak anlamlı iyileşme sağlıyor; ad içeren sorularda ise hafif
kayıp var. Bu sonuç görüldükten sonra akla gelen **ada duyarlı kural** (soruda bilinen hastalık/zararlı/etmen adı
geçiyorsa yeniden sıralamayı atla) test setine uydurma olmasın diye, kural sabitlendikten sonra yazılan **yeni 40
soruluk bir sette (test2)** bir kez ölçüldü:

| test2 (40 soru) | Hit@3 | Belirti (22) | Ad içeren (18) |
|---|---|---|---|
| Karma + ürün filtresi | 0,62 [0,47–0,78] | 0,32 | 1,00 |
| Her soruda yeniden sıralama | 0,72 | 0,55 | 0,94 |
| **Ada duyarlı yeniden sıralama** (kullanılan) | **0,75** [0,62–0,88] | **0,55** | **1,00** |

Fark (eşleştirilmiş bootstrap): +0,12 [+0,00, +0,25]. Kural, belirti sorularındaki kazancı koruyup ad içeren
sorulardaki kaybı kaldırıyor.

Geliştirme setinde denenen diğer yöntemler:
- **Bölüm başlığı düzeltmesi en büyük kazançtı:** Zirai Mücadele kitaplarında her talimatın numarasız BÜYÜK HARFLİ
  başlığı ("DOMATES MİLDİYÖSÜ") kayboluyor, parçalar sadece "4.2.4 İlaçlama tekniği" diye etiketleniyor ve bu genel
  parçalar her soruda öne çıkıyordu (MRR 0,62 → 0,68). "2.0 mm…", "4.7 x10¹⁰ spor/l" gibi ölçüler de başlık sanılıyordu.
- Ürün filtresi (genel kitaplarda başka ürüne ait 319 parçayı ele) — kullanılıyor.
- İlaç ekleri dizinden çıkarıldı: "Mildiyöye karşı hangi ilaçlar?" sorusunu artık yapılandırılmış ilaç tablosu
  karşılıyor; dağınık tablo metninin dil modeline doz sızdırmaması için bilinçli tercih (geliştirme Hit@3 0,79 → 0,75).
- Bölüm yönlendirme (bölüm ortalama embedding'i) ve embedding merkezleme: **kötüleştirdi / tutarlı katkısı yok** — elendi.

## 4. Cevap üretimi: yerel dil modeli

Dil modeli (MLX, 4-bit) sadece getirilen kaynaklarla, dört başlıklı (Olası sorun / Kontrol et / Hemen yapılacaklar /
İlaçlama zamanı) ve her maddesi kaynak numaralı bir cevap yazar; ilaç ve doz yazmaz. Üretici "açık alan" veya
"sera" dediyse diğer ortamın talimatı aramadan çıkarılır (aksi hâlde model açık alandaki üreticiye "serayı havalandır"
diyordu).

**Otomatik sadakat ölçümü** (`eval_answers.py`, 60 test durumu: 8 hastalık × farklı soru/not + 12 fotoğrafsız soru;
damıtma eğitim istemleriyle çakışma 0; sıcaklık 0, yani tekrarlanabilir):
- *Sayı sadakati*: cevaptaki her sayının (doz, gün, sıcaklık, oran) modelin gördüğü kaynaklarda geçme oranı
- *Atıf oranı*: içerik maddelerinden kaynak numarası taşıyanların oranı; *geçersiz atıf*: olmayan kaynağa atıf
- *Talimat kopyası*: istemdeki kalıpların cevaba aynen kopyalanması (küçük modellerin tipik hatası)

- *Atıf desteği*: kaynak numaralı her maddenin anlamlı kelimelerinin, gösterilen kaynakta geçme oranı; parantezde
  aynı maddeler **rastgele** kaynağa bağlandığında çıkan taban değer (atıfların gerçekten doğru kaynağı gösterip
  göstermediğini ayırır)

| Model | Sayı sadakati (desteksiz/toplam) | Atıf oranı | Geçersiz atıf / cevap | Talimat kopyası | Atıf desteği (rastgele) | Süre |
|---|---|---|---|---|---|---|
| Gemma 3 1B | 0,99 (2/421) | 0,01 | 0,02 | 0 | 0,30 (0,16) | 1,2 sn |
| **Gemma 3 1B + LoRA (damıtılmış)** | 0,99 (1/156) | **0,97** | **0,00** | 0 | 0,61 (0,49) | **3,6 sn** |
| Gemma 3 4B (öğretmen, yeniden sıralamalı) | **1,00 (0/165)** | 0,96 | 0,07 | 0 | **0,64** (0,45) | 9,7 sn |

- 742 sayıdan yalnızca 3'ü kaynaklarda yok (4B'de 0/165); ilaç ve doz zaten tablodan geliyor.
- Damıtılmış 1B, atıf oranında ve geçersiz atıfta öğretmenini bile geçiyor; atıfların **doğru kaynağı** gösterme
  düzeyinde ise geride (rastgeleye göre +0,13; öğretmen +0,21). Hız/kalite dengesi: 1B+LoRA ~2,6× hızlı.
- İlk 10 durumluk ölçümde (sıcaklık 0,2) sonuçlar çalıştırmadan çalıştırmaya oynuyordu (4B atıf oranı 0,98 / 0,89);
  bu yüzden son ölçüm 30 durum ve sıcaklık 0 ile yapıldı.

**Bulunan ve kapatılan güvenlik açıkları:**
- *Sessiz teşhis değişimi:* Talimatlarda hiç geçmeyen bir hastalıkta (hedef leke) arama en yakın konuyu (bakteriyel
  leke) getiriyor, model de teşhisi sessizce "bakteriyel leke"ye çeviriyordu. Artık hastalık belgelerde yoksa başka
  konu getirilmiyor.
- *Kaynaksız uydurma:* Kaynak yokken 4B genel tavsiyeler uydurup var olmayan "[1]"e atıf yapıyordu. Artık kaynak
  yoksa dil modeli **çağrılmıyor**; sabit ve dürüst bir "talimatlarda yok, il/ilçe müdürlüğüne danış" cevabı veriliyor.
- *Ek atıfları:* "Dozlar Ek 3'te verilmiştir" gibi çiftçiye anlamsız cümleler son işlemle temizleniyor.

İlk denemelerde 1B, talimatları sohbet sanıp "Tamam, anladım" diye cevap veriyor, `<end_of_turn>` sonrasında
durmuyor ve istem kalıplarını kopyalıyordu; tek kullanıcı mesajı, durma belirteci ve tekrar cezasıyla düzeldi ama
**kaynak göstermeyi hiç öğrenemedi**.

### Damıtma: 4B öğretmen → 1B öğrenci (LoRA)

1B projenin başlangıç hedefiydi (16 GB Mac'te hızlı, telefona taşınabilir boyut) ama kaynak gösteremiyordu.
1. **Veri** (`make_sft_data.py`): 8 hastalık × üretici notu × soru şablonlarından ve 25 metin sorusundan 300 benzersiz
   istem; test durumlarıyla çakışanlar hariç. Her istem asistanın gerçek arama hattından geçti, 4B cevap yazdı.
2. **Otomatik filtre:** sayı sadakati = 1,0, atıf oranı ≥ 0,5, geçersiz atıf yok, makul uzunluk → 300'den **265**
   örnek (239 eğitim / 26 doğrulama). Hedef leke örnekleri (öğretmenin teşhis değiştirdiği 30 örnek) çıkarıldı.
3. **Eğitim** (`train_lora.sh`, MLX): 4-bit Gemma 3 1B, 16 katmanda rank 8 LoRA (4,0 M parametre, %0,3), sadece cevap
   kısmında kayıp (`--mask-prompt`), 400 adım, ~27 dk. Doğrulama kaybı 1,51 → 0,67.
4. **Sonuç (60 durum, sıcaklık 0):** atıf oranı %1 → %97, geçersiz atıf 0; atıfların doğru kaynağı gösterme düzeyi
   rastgeleden +0,12 yüksek (öğretmen +0,19). 200. adım ara kaydı da denendi (ilk 10 durumda atıf desteği 0,55),
   son adaptör daha iyi.

Demo iki modda çalışır: `python app.py` (4B, en iyi kalite) ve `python app.py --fast` (1B + LoRA, ~3× hızlı).

### Hız (Apple M6, 16 GB, macOS 27)

| Adım | Süre |
|---|---|
| Sınıflandırma + OOD kontrolü | 9,5 ms |
| Dikkat haritası | 10 ms |
| Karma arama | 5 ms |
| Dil modeli | 1B: 180 token/sn · 4B: 56 token/sn |
| Uçtan uca cevap | 1B+LoRA: ~3,5 sn · 4B: ~10,9 sn |

## Kurulum ve kullanım

**Hızlı yol:** eğitilmiş sınıflandırıcı ve OOD bankaları [v1.0 sürümünde](https://github.com/gunbaz/domates-asistani/releases/tag/v1.0).
`models/` klasörüne koyarsanız aşağıdaki `train_mixed.py` ve `ood.py build` adımlarını atlayabilirsiniz:

```bash
gh release download v1.0 -R gunbaz/domates-asistani -D models
```

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements.txt
PY=python bash scripts/download_data.sh              # PlantVillage, PlantDoc, TAGEM PDF'leri
python scripts/build_index.py --model intfloat/multilingual-e5-small   # RAG dizini
python scripts/extract_pesticides.py                 # ilaç tablosu -> data/pesticides.json
python scripts/train_mixed.py --model vit_small_patch14_dinov2.lvd142m --lr 1e-4 --final-only
python scripts/ood.py build
python scripts/make_sft_data.py && bash scripts/train_lora.sh   # isteğe bağlı: damıtılmış 1B
python app.py                                        # http://127.0.0.1:7860  (--fast: 1B + LoRA)
python -m pytest                                     # birim testleri
```

**Telefondan kullanım (iPhone/Android, App Store gerekmez):** Mac'te `python app.py --telefon` çalıştırın; ekranda
yazan `http://<Mac IP>:7860` adresini aynı Wi-Fi'deki telefonda Safari ile açın ve **Paylaş → Ana Ekrana Ekle** deyin.
Uygulama ikonuyla tam ekran açılır, fotoğrafı doğrudan kamerayla çekebilirsiniz. Hesaplama Mac'te yapılır.
Evin dışından erişim için Mac'e ve telefona [Tailscale](https://tailscale.com) kurup Mac'in Tailscale adresini kullanın
(uygulamayı herkese açık internete açmayın).

| Script | Ne yapar |
|---|---|
| `prepare_data.py`, `prepare_plantdoc.py` | Veriyi tek zip'e paketler, bölmeleri/katları üretir |
| `train_classifier.py` | Sadece laboratuvar verisiyle eğitim (temel model) |
| `train_mixed.py` | Karma eğitim + 5 katlı CV + son model |
| `eval_field.py` | Bir modeli tarla fotoğraflarında ölçer |
| `ood.py` | "Domates yaprağı değil" bankası, eşik ve değerlendirme |
| `predict.py` | Tek fotoğraftan teşhis (ilk 3 + güven + OOD) |
| `build_index.py`, `rag.py`, `eval_retrieval.py` | PDF→parça→embedding, karma arama, arama ölçümü |
| `extract_pesticides.py`, `pesticides.py` | İlaç eklerinden koordinat tabanlı tablo çıkarımı, teşhise göre tablo |
| `assistant.py`, `eval_answers.py`, `app.py` | Uçtan uca asistan, cevap sadakati ölçümü, demo |
| `make_sft_data.py`, `train_lora.sh` | Damıtma verisi (4B öğretmen + otomatik filtre), 1B LoRA eğitimi |
| `benchmark.py` | Uçtan uca hız ölçümü |
| `expert_form.py` | Kör uzman değerlendirme formu üretimi ve analizi |

## Sınırlar ve dürüst notlar

- Tavsiye niteliğindedir; ilaçlamadan önce il/ilçe tarım müdürlüğüne danışılmalı ve **güncel ruhsat** Bitki Koruma
  Ürünleri veritabanından kontrol edilmelidir. Teknik talimatlardaki bazı etkili maddelerin ruhsatı sonradan
  değişmiş olabilir.
- Tarla doğruluğu 742 fotoğraflık küçük bir setle ölçüldü (± ~4 puan). Türkiye'den gerçek sera/tarla fotoğraflarıyla
  bağımsız bir test seti en önemli eksik.
- Son model tüm tarla verisiyle eğitildiği için onun tarla başarısı ayrıca ölçülemez; CV sonucu tahmindir.
- Cevap ölçümleri otomatik ve kelime düzeyinde (sayı sadakati, atıf, atıf desteği); bir ziraat mühendisinin cevapları
  doğruluk ve faydalılık açısından puanlaması henüz yapılmadı — en önemli değerlendirme eksiği. Bunun için **kör
  değerlendirme formu hazır**: `docs/uzman_degerlendirme_formu.csv` (60 durum × 2 model, A/B sırası rastgele, model
  adları gizli) + yönerge `docs/uzman_degerlendirme.md` + analiz `python scripts/expert_form.py analyze`.
- Test setleri orta büyüklükte (cevap: 60 durum; arama: 80 + 40 soru); arama sonuçları güven aralıklarıyla verildi,
  genel Hit@3 için aralık ±0,10–0,13 civarında. Soruları proje içinde yazdım; gerçek çiftçi sorularıyla test yok.
- Gemma 3 ve PlantVillage/PlantDoc lisans koşulları ticari kullanım öncesi ayrıca incelenmeli.

## Sonraki adımlar

1. **Uzman değerlendirmesi:** hazır formun bir bitki koruma uzmanınca doldurulması (ilk 30 durum ~1,5 saat).
2. **Türkiye'den bağımsız tarla test seti:** Seralardan/tarlalardan birkaç yüz etiketli fotoğraf; şu anki tarla
   başarısı tek bir kamu veri setiyle (PlantDoc) ölçüldü.
3. **Kırmızı örümcek ve hedef leke için tarla fotoğrafı** (şu an 2 ve 0 adet).
4. **Güncel ruhsat bağlantısı:** İlaç tablosunu Bitki Koruma Ürünleri veri tabanıyla eşleştirip ruhsatı düşmüş
   ürünleri işaretlemek.
5. **Belirti sorularında arama:** yeniden sıralamayla 0,55'e çıktı ama hâlâ zayıf; alana özgü (tarım) bir yeniden
   sıralayıcı veya embedding ince ayarı denenebilir.
6. **Sesli soru:** Sahada yazmak zor; yerel Whisper ile Türkçe sesli giriş.

## Veri ve lisanslar

PlantVillage (Hughes & Salathé, 2015), PlantDoc (Singh vd., 2020), Imagenette (fast.ai), TAGEM teknik talimatları
(tarimorman.gov.tr). Veriler depoya dahil değildir; `scripts/download_data.sh` ile indirilir.
