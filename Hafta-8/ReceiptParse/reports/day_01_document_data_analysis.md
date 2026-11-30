# ReceiptParse — Gün 1 Teknik Raporu

**Hafta:** 8
**Tarih:** 30 Kasım 2026
**Proje:** ReceiptParse
**Aşama:** Document Data Analysis
**Durum:** Veri hazırlama ve çıktı sözleşmesi tasarımı

---

## 1. Projenin amacı ve iş problemi

ReceiptParse, finansal fişlerde bulunan yapılandırılmamış bilgilerin
standart, doğrulanabilir ve programatik olarak işlenebilir JSON
nesnelerine dönüştürülmesini amaçlayan bir AI Engineering projesidir.

Projenin hedef kullanım alanları otomatik muhasebe, kurumsal masraf
yönetimi, finansal belge işleme ve intelligent document processing
sistemleridir.

Ürün adı, miktar, birim fiyat, satır tutarı, vergi, indirim,
genel toplam ve ödeme bilgilerinin çıkarılması hedeflenmektedir.

Temel amaç yalnızca bilgi çıkarmak değil, çıkarılan bilgilerin yapısal
ve finansal tutarlılığını da değerlendirmektir.

## 2. LLM Orchestration yaklaşımı

Bir LLM tek başına metin veya yapılandırılmış veri üretebilen bir modeldir.
LLM tabanlı uygulama ise modelin veri hazırlama, prompt yönetimi,
çıktı doğrulama, hata yönetimi ve değerlendirme bileşenleriyle
birlikte kullanıldığı sistemdir.

ReceiptParse için planlanan mimari:

    Receipt Image
          |
          v
    Text Extraction
          |
          v
    LLM Orchestration
          |
          v
    Structured JSON Output
          |
          v
    Pydantic Validation
          |
          v
    Financial Validation
          |
          v
    Human Review / Final Output

HealthBrief projesinde doğrudan model inference ve fine-tuning
üzerinde çalışılmıştı. ReceiptParse'te ise model ağırlıklarını
değiştirmek zorunda kalmadan güvenilir bir uygulama pipeline'ı
oluşturmak hedeflenmektedir.

İlk gün herhangi bir LLM, API sağlayıcısı veya LangChain
entegrasyonu kullanılmamıştır.

## 3. Dataset bilgileri ve lisansı

Kullanılan veri seti CORD v2 (Consolidated Receipt Dataset) veri setidir.

| Özellik | Değer |
|---|---|
| Dataset | naver-clova-ix/cord-v2 |
| Revision | 7f0115a4b758a71d6473b8d085751692da2fef98 |
| Lisans kaydı | cc-by-4.0 |
| Orijinal Train | 800 |
| Orijinal Validation | 100 |
| Orijinal Test | 100 |
| Toplam | 1000 |
| Görüntü formatı | PNG |
| Görüntü modu | RGB |
| Ground Truth | JSON String |

Veri seti fiş görüntüleri, kelime anotasyonları, koordinatlar
ve yapılandırılmış finansal etiketlerden oluşmaktadır.

Kaynaklar:

- https://huggingface.co/datasets/naver-clova-ix/cord-v2
- https://github.com/clovaai/cord

Dataset revision veri yüklenmeden önce sabitlenmiştir.

## 4. Dataset sampling stratejisi

Örnekleme seed 42 kullanılarak rastgele ve tekrarsız biçimde
gerçekleştirilmiştir.

| Split | Orijinal boyut | Çalışma boyutu |
|---|---:|---:|
| Development | 800 | 80 |
| Validation | 100 | 20 |
| Final Test | 100 | Kullanılmadı |

Development kümesi veri geliştirme, şema tasarımı ve ileride
prompt örneklerinin hazırlanması amacıyla kullanılacaktır.

Validation kümesi extraction konfigürasyonlarını değerlendirmek
için kullanılacaktır.

Final test etiketleri ilk gün incelenmemiştir.

Toplam 100 benzersiz belge kimliği oluşturulmuştur.

## 5. Data quality sonuçları

| check | evaluation_unit | total_records | affected_records | affected_rate |
| --- | --- | --- | --- | --- |
| Missing Image | document | 100 | 0 | 0.0 |
| Invalid JSON | document | 100 | 0 | 0.0 |
| Empty Text | document | 100 | 0 | 0.0 |
| Duplicate Image | image | 100 | 0 | 0.0 |
| Missing Menu | document | 100 | 0 | 0.0 |
| Missing Total | document | 100 | 3 | 3.0 |
| Missing Price | item | 254 | 0 | 0.0 |
| Missing Quantity | item | 254 | 0 | 0.0 |
| Missing Date Annotation | document | 100 | 100 | 100.0 |
| Split Overlap | unique_image | 100 | 0 | 0.0 |

Veri kalitesi analizinde görüntü, JSON, metin, ürün,
finansal alanlar ve duplicate kontrolleri gerçekleştirilmiştir.

Eksik finansal bilgiler silinmemiş veya sıfırla doldurulmamıştır.

Üç belgede genel toplam referansı eksiktir. Tarih için 100 belgenin
tamamında güvenilir anotasyon tespit edilememiştir.

Missing Date Annotation, fiş üzerinde tarih bulunmadığını değil,
referans tarih etiketinin bulunmadığını ifade etmektedir.

Ürün düzeyindeki Missing Price ve Missing Quantity sonuçları
aşağıdaki coverage doğrulamasıyla birlikte değerlendirilmelidir.

## 6. Field coverage analizi

100 belge ve 254 ana ürün kaydı üzerinde finansal alanların
bulunma oranları incelenmiştir.

### Kaydedilmiş coverage sonuçları

| field | evaluation_unit | total_records | available_records | missing_records | coverage_rate |
| --- | --- | --- | --- | --- | --- |
| menu.nm | item | 254 | 254 | 0 | 100.0 |
| menu.cnt | item | 254 | 254 | 0 | 100.0 |
| menu.unitprice | item | 254 | 254 | 0 | 100.0 |
| menu.price | item | 254 | 254 | 0 | 100.0 |
| menu.discountprice | item | 254 | 254 | 0 | 100.0 |
| sub_total.subtotal_price | document | 100 | 66 | 34 | 66.0 |
| sub_total.tax_price | document | 100 | 44 | 56 | 44.0 |
| sub_total.service_price | document | 100 | 14 | 86 | 14.0 |
| total.total_price | document | 100 | 97 | 3 | 97.0 |
| total.cashprice | document | 100 | 54 | 46 | 54.0 |
| total.changeprice | document | 100 | 55 | 45 | 55.0 |

### Ürün alanlarının eksik değer doğrulaması

| field | recorded_available | verified_available | verified_missing | verified_coverage_rate | status |
| --- | --- | --- | --- | --- | --- |
| menu.nm | 254 | 252 | 2 | 99.21 | MISMATCH |
| menu.cnt | 254 | 246 | 8 | 96.85 | MISMATCH |
| menu.unitprice | 254 | 88 | 166 | 34.65 | MISMATCH |
| menu.price | 254 | 252 | 2 | 99.21 | MISMATCH |
| menu.discountprice | 254 | 10 | 244 | 3.94 | MISMATCH |

5 ürün alanında kayıtlı coverage sonucu yeniden hesaplanan değerle uyuşmamaktadır. Aşağıdaki doğrulama tablosundaki değerler esas alınmalıdır. Önceki CSV ve grafikler bu rapor hücresinde değiştirilmemiştir.

Pandas tarafından oluşturulan NaN değerlerinin None değerlerinden
ayrı ele alınması gerektiği belirlenmiştir.

Coverage oranı alanın mevcut olduğunu gösterir. Alanın doğru
anotasyona veya geçerli bir finansal değere sahip olduğunu
tek başına kanıtlamaz.

Belge düzeyinde genel toplam, ara toplam, nakit ödeme,
para üstü, vergi ve hizmet bedeli farklı bulunma oranlarına sahiptir.

Bu farklılıklar opsiyonel JSON alanlarının tasarımında dikkate alınmıştır.

![Field Coverage](../figures/field_coverage.png)

Grafik kaydedilmiş coverage raporunu temsil eder.
Uyuşmazlık varsa ürün sütunları güncel kabul edilmemelidir.

## 7. Document complexity analizi

Görüntü boyutları, ürün sayısı, kelime sayısı, karakter sayısı
ve anotasyon satırı sayısı hesaplanmıştır.

| statistic | image_width | image_height | item_count | word_count | character_count | line_count |
| --- | --- | --- | --- | --- | --- | --- |
| min | 312.0 | 416.0 | 1.0 | 5.0 | 27.0 | 3.0 |
| max | 3024.0 | 4096.0 | 11.0 | 81.0 | 498.0 | 51.0 |
| mean | 1003.77 | 1592.14 | 2.54 | 23.8 | 141.19 | 13.22 |
| median | 864.0 | 1296.0 | 2.0 | 21.5 | 123.5 | 11.0 |
| std | 570.43 | 1012.5 | 2.04 | 13.46 | 78.1 | 8.02 |
| p95 | 2304.0 | 4096.0 | 6.05 | 49.05 | 273.0 | 27.05 |

Ortalama belge 23,80 etiketlenmiş kelime ve 2,54 ana ürün
içermektedir.

En uzun referans metni 81 kelime ve 498 karakterden oluşmaktadır.

Bu dağılımlar daha sonra uzunluk ve ürün sayısına göre extraction
performansının değerlendirilmesinde kullanılacaktır.

Mevcut kelime sayıları chunking işleminin gerekli olduğunu
tek başına göstermemektedir.

![Word Distribution](../figures/receipt_word_distribution.png)

![Item Distribution](../figures/receipt_item_distribution.png)

## 8. OCR ve ground truth ayrımı

Model girdileri valid_line içerisindeki words.text alanlarından
oluşturulmuştur.

Kelimeler boşlukla, anotasyon grupları satır sonlarıyla
birleştirilmiştir.

Model girdisinde yalnızca:

- document_id
- document_text

bulunmaktadır.

Evaluation target dosyasında document_id ve orijinal ground_truth
nesnesi saklanmaktadır.

gt_parse, category, group_id, is_key ve koordinat bilgileri
doğrudan model metnine aktarılmamıştır.

100 input ve 100 target oluşturulmuş, boş belge bulunmamıştır.

Metin kaynağı reference_transcription olarak tanımlanmıştır.

Bu nedenle ilk extraction deneyi gerçek bir OCR değerlendirmesi
değil, post-OCR parsing baseline olacaktır.

Referans anotasyonlarının sıralaması ve gruplandırılması metne
dolaylı olarak yansıyabilir.

Beş örneğin görüntü-metin karşılaştırmasının tamamına ilişkin
görsel doğrulama henüz belgelenmemiştir.

## 9. Structured JSON Schema tasarımı

ReceiptParse Schema V1 üç Pydantic modelinden oluşmaktadır:

- ReceiptItem
- PaymentDetails
- ReceiptDocument

Finansal değerlerde Decimal kullanılmıştır.
Eksik değerler null olarak korunmaktadır.
Tanımlanmamış alanlar extra="forbid" ile reddedilmektedir.

Toplam 14 hedef alan tanımlanmıştır.
Bunların 12'si CORD alanlarıyla eşleştirilmiştir.

receipt_date ve currency güvenilir gold referansı bulunmayan
alanlar olarak işaretlenmiştir.

Schema validation, finansal tutarlılık ve extraction doğruluğu
birbirinden ayrı değerlendirme katmanlarıdır.

Geçerli bir JSON, içerisindeki finansal bilgilerin doğru
olduğunu garanti etmez.

Şema dosyası: ../configs/receipt_schema_v1.json

## 10. Financial consistency analizi

80 development belgesindeki 565 parasal değer anotasyonu
incelenmiştir.

| Format | Adet |
|---|---:|
| Comma Separator | 343 |
| Dot Separator | 129 |
| Plain Integer | 42 |
| Mixed Separators | 24 |
| Currency Prefix | 14 |
| At Symbol Prefix | 8 |
| Other Format | 5 |

Virgül, nokta, para birimi sembolleri, negatif değerler,
parantezli gösterimler ve belirsiz eksi işaretleri tespit edilmiştir.

Sayı biçimleri doğrulanmadan otomatik olarak normalize edilmemiştir.

Beş development belgesi üzerinde dört finansal ilişki incelenmiştir:

- Quantity × Unit Price = Line Total
- Sum of Line Totals ≈ Subtotal
- Subtotal + Tax + Service − Discount ≈ Total
- Cash Amount − Total ≈ Change Amount

| check_type | PASS | FAIL | NOT_VERIFIABLE |
| --- | --- | --- | --- |
| Cash Calculation | 0 | 0 | 5 |
| Item Calculation | 0 | 0 | 9 |
| Subtotal Calculation | 0 | 0 | 5 |
| Total Calculation | 0 | 0 | 5 |

| Durum | Adet |
|---|---:|
| Toplam kontrol | 24 |
| PASS | 0 |
| FAIL | 0 |
| NOT_VERIFIABLE | 24 |

İlk otomatik çalıştırmada 24 kontrolün tamamı NOT_VERIFIABLE
olarak sonuçlanmıştır.

Yukarıdaki tablo, diskte bulunan en güncel raporu göstermektedir.

Ürün hesaplamalarında sıfır, toplu finansal hesaplamalarda bir
parasal birim geçici tolerans olarak kullanılmıştır.

Eksik vergi, hizmet bedeli ve indirim bilgileri sıfır kabul edilmemiştir.

NOT_VERIFIABLE, matematiksel ilişkinin yanlış olduğunu değil,
eldeki bilgilerle güvenilir biçimde doğrulanamadığını gösterir.

FAIL ise kontrol edilen aritmetik ilişkinin uyuşmadığını gösterir;
belgenin kesinlikle hatalı olduğunu kanıtlamaz.

## 11. Data leakage riskleri

Dataset revision sabitlenmiş, benzersiz belge kimlikleri
oluşturulmuş ve görüntülerin RGB piksel içeriğinden SHA-256
hash değerleri hesaplanmıştır.

İlk veri bütünlüğü kontrolünde development-validation arasında
exact image overlap bulunmamıştır.

Exact hash kontrolü yeniden boyutlandırılmış veya değiştirilmiş
benzer görüntüleri tespit etmeyi garanti etmez.

Model girdisi ve değerlendirme hedefleri ayrı dosyalarda tutulmaktadır.

Validation kümesinin dağılımları veri analizinde incelenmiştir.
Bu nedenle validation bağımsız final test olarak değerlendirilmemelidir.

Final test kümesi cuma gününe kadar değerlendirme dışında tutulacaktır.

## 12. Otomatik test sonuçları

| test_name | status | details |
| --- | --- | --- |
| Sample Integrity | PASS | 80 development and 20 validation; no test split |
| Document ID Uniqueness | PASS | 100 unique document IDs |
| Split Leakage | PASS | Image hashes recomputed; exact split overlap = 0 |
| Ground Truth Validity | PASS | 100 valid and aligned ground truth objects |
| Input Validity | PASS | 100 non-empty inputs; reference text and input schema verified |
| Schema Validity | PASS | 2 valid examples accepted; 7 invalid examples rejected |

| Kontrol | Sonuç |
|---|---:|
| Toplam test | 6 |
| Başarılı | 6 |
| Başarısız | 0 |

Başarısız testler gizlenmemiştir.

Otomatik testlerin geçilmesi veri ve şema bütünlüğünü destekler;
henüz extraction doğruluğunu, OCR performansını veya finansal
güvenilirliği kanıtlamaz.

## 13. Veri setinin sınırlamaları

- Çalışma örneklemi 100 belgeyle sınırlıdır.
- Belgeler ağırlıklı olarak Endonezya kaynaklı fişlerden oluşmaktadır.
- Tarih ve para birimi için güvenilir gold referansı bulunmamaktadır.
- Bazı ürün ve finansal alanlar eksiktir.
- Sayısal değerler farklı ve belirsiz biçimlerde yazılabilmektedir.
- Referans transkripsiyon gerçek OCR çıktısını temsil etmemektedir.
- Referans metnin sıralaması fiziksel belge düzeninden farklı olabilir.
- Exact hash kontrolü near-duplicate görüntüleri kapsamaz.
- Sonuçlar farklı ülke, dil ve belge türlerine genellenmiş değildir.

## 14. Teknik öğrenimler

Bugünkü çalışma üzerinden aşağıdaki teknik kavramlar uygulamalı
olarak değerlendirilmiştir.

### Generative AI ve Information Extraction

HealthBrief metin özetleme amacıyla yeni metin üretirken,
ReceiptParse mevcut belge bilgilerini yapılandırılmış biçimde
çıkarmayı hedeflemektedir.

### Structured ve Unstructured Data

Fiş görüntüleri ve serbest metinler yapılandırılmamış veri
niteliğindedir. JSON şeması bu bilgileri standart alanlara dönüştürür.

### Structured Output

Yapılandırılmış çıktı, verinin programatik olarak işlenmesini,
doğrulanmasını ve başka sistemlere aktarılmasını kolaylaştırır.

### Deterministic ve Probabilistic işlemler

LLM extraction işlemleri olasılıksal model davranışına dayanabilir.
Finansal hesaplamalar ve belirlenmiş validation kuralları ise
Python ile deterministik şekilde gerçekleştirilebilir.

### Finansal doğrulama

Decimal kullanılması sayı hassasiyetini korur ancak yanlış
normalizasyonu tek başına engellemez.

Geçerli JSON, matematiksel olarak tutarlı çıktı ve kaynağa sadık
çıktı birbirinden farklı doğruluk seviyeleridir.

### OCR ve extraction ayrımı

OCR hatası görüntüdeki bilginin yanlış okunmasıdır.
Extraction hatası ise mevcut metnin yanlış alana aktarılması,
atlanması veya yanlış yorumlanmasıdır.

Bugün OCR motoru kullanılmadığından bu hata türlerinin model
performansı üzerindeki etkisi henüz ölçülmemiştir.

## 15. Salı gününe hazırlık

İlk gün ReceiptParse uygulamasının veri ve şema temeli oluşturulmuştur.

Hazırlanan bileşenler:

- Sabit development ve validation örneklemi
- Dataset manifest
- Veri kalitesi ve coverage raporları
- Belge karmaşıklığı istatistikleri
- Ayrılmış model input ve evaluation target dosyaları
- ReceiptParse Schema V1
- Finansal format ve tutarlılık incelemesi
- Otomatik test sonuçları

Bir sonraki aşamada hazırlanan belge metinleri ve çıktı sözleşmesi
LLM tabanlı information extraction çalışmaları için kullanılacaktır.

İlk gün LLM modeli indirilmemiş, API sağlayıcısı seçilmemiş,
prompt gönderilmemiş ve fine-tuning gerçekleştirilmemiştir.

Açık kalan coverage uyuşmazlıkları, başarısız testler veya
doğrulanamayan finansal kontroller tamamlanmış gibi
değerlendirilmemelidir.

---

**ReceiptParse — Day 01 | Document Data Analysis**
