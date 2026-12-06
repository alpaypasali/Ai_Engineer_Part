# ReceiptParse — Week 08 Final Review

**Program:** AI Engineer / GenAI Engineer V5  
**Hafta:** 30 Kasım–6 Aralık 2026 · **Seviye:** Junior+ / Mid-Level  
**Release notebook:** `notebooks/06_project_release.ipynb`

## 1. Projenin amacı

ReceiptParse projesinde fiş transkripsiyonlarını yerel LLM ile yapılandırılmış veriye dönüştüren, çıktı şemasını ve finansal tutarlılığı kontrol eden, gerektiğinde insan incelemesi isteyen bir uygulama geliştirdim. Hedefim yalnızca JSON üretmek değil; farklı prompt stratejilerini karşılaştırmak, bağımsız veri üzerinde ölçüm yapmak, hataları incelemek ve notebook dışında çalışan bir prototip oluşturmaktı. Model eğitimi veya fine-tuning gerçekleştirmedim.

## 2. Hafta boyunca gerçekleştirilen çalışmalar

| Gün | Konu | Tamamlanan uygulama |
|---|---|---|
| Pazartesi | Document Data Analysis | CORD-v2 veri hazırlığı, referans transkripsiyon, 80 development / 20 validation ayrımı ve şema tasarımı |
| Salı | Prompt Engineering | Aynı 10 validation fişinde Zero-Shot, Schema-Guided ve Few-Shot karşılaştırması; Few-Shot F1 %96,20 |
| Çarşamba | Chains & Output Validation | LCEL, üç parser türü, parasal normalizasyon, Pydantic ve finansal doğrulama, karar politikası |
| Perşembe | Memory, Streaming & Grounding | Session yönetimi, streaming, üç belgeli chunking karşılaştırması, 10 belgeli kaynak doğrulama deneyi |
| Cuma | Final Evaluation & CLI | LangSmith temsili trace, 100 test belgesi, alan bazlı değerlendirme, beş hata analizi, bağımsız JSON CLI |
| Cumartesi | Kaggle Lab | Bu haftaya özel olarak atlandı; sonraki güne aktarılmadı. |
| Pazar | Project Release | Dosya bütünlüğü, CLI reproducibility, kayıtlı metrik kontrolü, üç otomatik test, tek CLI iyileştirmesi ve dokümantasyon |

## 3. Öğrenilen teknik kavramlar

LangChain bir LLM değildir; prompt, model çağrısı, parser ve diğer bileşenleri düzenleyen orkestrasyon aracıdır. LLM Orchestration sayesinde bileşenleri tekrar kullanılabilir bir akışta birleştirdim. LCEL ile `ChatPromptTemplate | ChatOllama | StrOutputParser` zincirini kurdum; Runnable arayüzü bileşenleri `invoke()` veya desteklenen durumlarda `stream()` gibi metotlarla çalıştırmayı sağlar. Prompt Template, sabit talimatlarla değişken belge içeriğini ayırır. Few-Shot prompting bağlam içinde çözülmüş örnekler verir; fine-tuning ise model parametrelerini veya adaptör ağırlıklarını eğitimle değiştirir. Bu projede yalnızca ilk yaklaşım kullanıldı.

Structured Output deneylerinde `StrOutputParser` metin, `JsonOutputParser` ayrıştırılmış JSON verisi, `PydanticOutputParser` ise belirtilen Pydantic modeline uygun nesne üretmeyi hedefler. Geçerli JSON sözdizimi, alanların şemaya uygun olduğu anlamına gelmez; şema geçerliliği de kaynak doğruluğunu kanıtlamaz. Çarşamba günü ayrıca `Decimal` ile parasal normalizasyon ve finansal doğrulama katmanlarını kurdum.

LLM çağrıları, geçmiş açıkça aktarılmadığında stateless olarak ele alınır. Message History geçmiş mesajların saklanması; Memory Management bu geçmişin oturum, uzunluk ve bağlam sınırları açısından yönetilmesidir. Session ID ile ayrı geçmişler kullandım. Context window prompt, geçmiş ve üretilen çıktı için sınırlı token bütçesidir. Streaming ilk görünür çıktı bekleme süresini azaltabilir, ancak toplam inference süresinin azalmasını garanti etmez. Tek belgeli deneyde ilk çıktı 3,347 sn'den 0,035 sn'ye inmişti; bu genel benchmark değildir.

Chunking, uzun metinler context window'a sığmadığında veya retrieval için küçük parçalar gerektiğinde yararlı olabilir. Üç development belgesinde Full Text / Chunk-Based yöntemlerinin çağrı sayıları 3/11, input token değerleri 7415/24961, süreleri 40,57/65,01 sn oldu. Chunking ek ürünler ve merge çakışmaları üretti; toplam eşleşmesindeki iyileşme bir manuel düzeltme içeriyordu. Kısa fişler için Full Text korundu. Memory ve Chunking final pipeline'da aktif değildir.

Hallucination kaynakta desteklenmeyen bilgi üretimi; Wrong Field Association ise var olan bir değerin yanlış alan veya ürünle ilişkilendirilmesidir. Source Grounding deneyinde 63 desteklenen, 1 desteklenmeyen ve 32 doğrulanamayan alan bulundu; %98,44 destek oranı 64 doğrulanabilir alana aittir. Basit kaynak eşleştirmesi yanlış ilişkileri ve eksik alanları her zaman bulamaz. Finansal tutarlılık kontrolleri de yanlış ürün ilişkilerini veya kaynakta olmayan fakat matematiksel olarak tutarlı sonuçları garanti dışı bırakmaz. Source Grounding final pipeline'a entegre edilmedi.

LangSmith observability, tracing, gecikme, token tüketimi ve değerlendirme süreçlerini incelemek için kullanıldı. Trace bir isteğin işlem ağacını, Run tek bir işlem adımını temsil eder. Temsili denemede 1 başarılı trace, 2,68 sn chain latency, yaklaşık 2011 token ve 3 child run kaydedildi. Tracing gerçek belgelerin final değerlendirmesinden önce kapatıldı. Offline Evaluation sabit veri setinde, Online Evaluation gerçek kullanım sırasında yürütülür; projede offline değerlendirme yapıldı, online evaluator çalıştırılmadı. LangServe kavramı öğrenildi, yeni servis geliştirilmedi. CLI terminal üzerinden kullanılır; API başka yazılımların uygulamayla programatik iletişimine olanak sağlar.

## 4. Final model performansı

Qwen2.5-7B-Instruct (`qwen2.5:7b`), Ollama, temperature 0, seed 42, context 4096, max output 1024, Full Text ve Schema V1.1 kullanıldı. Final test split'i 100 belge içeriyordu; bütün kayıtlar korundu. Release kodundaki gerçek Few-Shot örnekleri COFFEE ve PIZZA'dır. Cuma notebook kodu da bunları gösterir; salı validation örnekleri `train_281` ve `train_33` idi. Çalışma anındaki tam prompt kayıtları yoktur; bu konfigürasyon farkı gizlenmemiştir.

| Metrik | Validation (10) | Final Test (100) |
|---|---:|---:|
| JSON Validity | %100 | %99 |
| Schema Validity | %100 | %89 |
| Total Exact Match | %100 | %71,25 (57/80) |
| Item Name Exact Match | %95,65 | %79,28 |
| Quantity Exact Match | — | %83,57 |
| Line Total Exact Match | %91,30 | %58,02 |
| Field Precision | %96,20 | %75,82 |
| Field Recall | %96,20 | %73,60 |
| Field Micro-F1 | %96,20 | %74,70 |
| Mean Latency | 4,31 sn | 6,02 sn |
| P95 Latency | — | 12,84 sn |
| Human Review Rate | — | %66 |

Final pipeline süresi 602,28 sn; kullanılabilir yapısal tahmin sayısı 89, başarısız tahmin sayısı 11'dir. Ham model cevabı ve token değerleri kaydedilmedi. Başarısız kayıtlar metriklerden çıkarılmadı. 916 alan karşılaştırmasında 750 değerlendirilebilir referans, 104 eksik referans durumu ve 62 normalizasyon dışı alan raporlandı. Mevcut referans kapsamı %92,36'dır. Genel toplam oranı yalnızca 80 değerlendirilebilir belgeye dayanır: 57 doğru, 23 yanlış/eksik, 15 normalize edilemeyen, 5 eksik referans. Alt ürünler ve opsiyonel alanlar Field Micro-F1 hesabında yer almadı.

Kaydedilen TP=552, FP=176, FN=198 değerlerinden Precision = TP/(TP+FP), Recall = TP/(TP+FN), Micro-F1 = 2TP/(2TP+FP+FN) hesaplandı. Pazar günü üç metrik ve sekiz kayıt sayacı yeniden kontrol edildi: **11/11 PASS**. Bu, kaynak referanslardan yeniden skor üretildiği anlamına gelmez. 100 belgeli inference tekrarlanmadı.

Validation ve final test arasındaki farkın tümü genelleme kaybı değildir: farklı örneklem büyüklüğü, değişen Few-Shot örnekleri, sonradan düzeltilen referans normalizasyonu ve şemadan geçmeyen ham cevapların değerlendirilememesi de etkilidir. Latency ölçüm kapsamları farklı olduğundan doğrudan hız karşılaştırması yapılmadı. Micro-F1 tek başına kritik finansal alanların doğruluğunu göstermez; Line Total Exact Match özellikle düşüktür.

34 belge otomatik kabul edildi, 66 belge incelemeye yönlendirildi. Financial PASS=0, FAIL=16, NOT_VERIFIABLE=84. Human Review Rate (66/100) bir iş akışı metriğidir, doğruluk metriği değildir. `test_29` yanlış ürün hiyerarşisi ve miktar bilgisi içerdiği halde otomatik kabul edilmiştir. `test_70` Invalid JSON, `test_41` Invalid Amount, `test_85` satır tutarı/normalizasyon, `test_99` alt ürün/rounding/ödeme temsili sorunlarını göstermiştir. Ayrıntılar günlük rapor ve `final_error_analysis.csv` dosyasındadır.

## 5. Otomatik test sonuçları

| Test | Gerçek sonuç | Durum |
|---|---|---|
| Invalid Input | REQUIRES_REVIEW / INVALID_INPUT | PASS |
| Invalid JSON | REQUIRES_REVIEW / INVALID_JSON | PASS |
| Financial Mismatch | REQUIRES_REVIEW / FINANCIAL_MISMATCH | PASS |

Üç test `unittest.mock` ve `assert` ile çalıştırıldı, model çağrısı gerçekleşmedi. Sonuçlar `final_test_results.csv` dosyasına kaydedildi; toplu assert başarılı oldu. Önceki günlerin çalıştırılmamış veya doğrulanmamış otomatik test paketleri bu 3/3 sonuca dahil değildir.

## 6. CLI ve yeniden çalıştırma sonuçları

15/15 temel dosya mevcut (`artifact_integrity.csv`). Bu kontrol yalnızca dosya mevcudiyetidir. `reproducibility_check.csv` içinde 11 PASS, 2 RECORDED (gerçek Few-Shot örnekleri), 0 FAIL kaydedildi. Beş model parametresi, chain yapısı ve şema kontrolü başarılıydı. CLI ayrı Python süreçlerinde çalıştı; notebook değişkenlerine bağımlı değildi.

| Belge | JSON / Schema | Financial Status | Review | CLI |
|---|---|---|---|---|
| sample_receipt (`--file`) | True / True | NOT_VERIFIABLE | False | PASS |
| train_103 | True / True | FAIL | True | PASS |
| train_333 | True / True | NOT_VERIFIABLE | True | PASS |
| train_527 | True / True | NOT_VERIFIABLE | True | PASS |

Dört süreç de dönüş kodu 0 ve ayrıştırılabilir JSON üretti. Bu demo çalışma kabiliyetini gösterir; bütün alanların doğru olduğunu veya tüm ortamlarda aynı sonuçların alınacağını kanıtlamaz. Cuma günkü üç CLI ekran görüntüsü README'de kullanıldı.

## 7. Gerçekleştirilen son iyileştirme

Tek uygulama değişikliği `predict.py` içindeki dosya okuma hata yönetimidir. Bulunmayan dosya `FILE_NOT_FOUND`, okunamayan dosya `FILE_READ_ERROR` ile kontrollü JSON sonucu döndürecek şekilde düzenlendi. Geçerli `receipt.txt` ve bulunmayan `nonexistent.txt` komutları başarıyla gösterildi (2/2 manuel demo). Okunamayan dosya ve boş dosya senaryoları ayrı dosya demolarıyla denenmedi; boş metin kontrolü daha önce başarılıdır. Model, prompt, Pydantic şeması, extraction ve karar kuralları değiştirilmedi. Final metrikler korunmuştur.

## 8. Sistem sınırlamaları ve release kararı

Yüksek JSON/şema geçerliliği finansal doğruluğun garantisi değildir. Sayı formatları, ürün ilişkileri, hiyerarşik alt ürünler, rounding, nakit dışı ödeme alanları, eksik referanslar ve sıra bazlı eşleştirme önemli sınırlamalardır. Hash çakışması 0 raporlanmış olsa da kullanılan yöntemlerin günler arası eşdeğerliği bağımsız olarak doğrulanmamıştır. OCR performansı, model digest'i, tam ortam reproduksiyonu, kapsamlı güvenlik testleri ve production yük testleri doğrulanmamıştır. Few-Shot konfigürasyon farkı ile eksik ham cevap/token kayıtları deneyin yeniden üretilebilirliğini sınırlar. Bu nedenlerle model performansı, uygulamanın çalışabilirliği ve üretim güvenilirliği birbirinden ayrı değerlendirilmelidir.

| Kullanım alanı | Karar | Gerekçe |
|---|---|---|
| Eğitim / GitHub portföyü | APPROVED | Öğrenme hedefleri uygulanmış ve deneyler belgelenmiştir. |
| Yerel GenAI prototipi | APPROVED | Notebook dışında çalışır; üç hata testi başarılıdır. |
| İnsan denetimli bilgi çıkarımı | PROTOTYPE ONLY | İnceleme mekanizması var ancak bütün hataları bulamıyor. |
| Tam otomatik muhasebe | REJECTED | Finansal alan doğruluğu ve doğrulama kapsamı yetersiz. |
| Production Deployment | REJECTED | Güvenilirlik ve deney bütünlüğü sınırlamaları mevcut. |

**Sonuç:** ReceiptParse, ölçülmüş performansı ve açıkça belirtilen sınırlamalarıyla tamamlanmış bir eğitim/portföy prototipidir. Haftalık çalışma dosyaları korunur. GitHub'a yüklemeden önce `.env`, API anahtarları, model ağırlıkları, notebook çıktıları ve kaynak metin içeren kayıtlar gizlilik/lisans açısından kontrol edilmelidir. Bu rapor GitHub commit veya push işleminin gerçekleştirildiğini iddia etmez.
