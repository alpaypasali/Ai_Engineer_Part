# ReceiptParse — Day 04: Memory, Streaming, Chunking & Source Grounding

**Program:** AI Engineer / GenAI Engineer V5 — Hafta 8  
**Proje:** ReceiptParse  
**Notebook:** `notebooks/04_memory_streaming_chunking.ipynb`  
**Gün:** Perşembe — 3 Aralık 2026 (V5 planındaki çalışma günü)  
**Model:** Qwen2.5:7b (Ollama)  
**Framework:** LangChain, Pydantic, pandas

## 1. Günün amacı

Bugünün amacı LLM uygulamalarında mesaj geçmişinin yönetimini, streaming ile standart inference arasındaki farkı, uzun belgelerin parçalara ayrılmasını ve model çıktılarının kaynak metinle doğrulanmasını uygulamalı olarak incelemektir.

ReceiptParse projesinde önceki gün geliştirilen JSON parsing, Pydantic schema validation ve financial consistency kontrollerine ek olarak bağımsız bir source grounding doğrulama fonksiyonu oluşturulmuştur. Mevcut Few-Shot prompt ve JSON şeması korunmuştur.

Deneylerde `temperature=0`, `seed=42`, `num_ctx=4096` ve `num_predict=1024` ayarları kullanılmıştır. Chunking karşılaştırması development belgelerinde, source grounding değerlendirmesi ise Salı günü kaydedilen 10 validation çıktısında yapılmıştır. Test split üzerinde yeni bir değerlendirme yapılmamıştır.

## 2. Message History ve Memory Management

LLM ile çok turlu iletişim kurabilmek için geçmiş mesajların uygulama tarafından saklanması ve sonraki model çağrısına aktarılması gerekir. LangChain içerisinde `ChatPromptTemplate`, `MessagesPlaceholder` ve `InMemoryChatMessageHistory` kullanılarak manuel bir mesaj geçmişi oluşturulmuştur.

`train_281` belgesi üzerinden yapılan uygulamada ilk model cevabı ürün bilgisini ve 10450 toplamını içermiştir. Kullanıcı ve asistan mesajları history nesnesine eklenmiş, sonraki çağrıda önceki fişin toplamı sorulmuştur. Model 10450 değerini tekrar döndürmüştür. İlk turdan sonra geçmişte iki, ikinci turdan sonra dört mesaj bulunmuştur.

### Message History ve Memory arasındaki fark

Message History, kullanıcı ve asistan mesajlarının sıralı kaydıdır. Memory Management ise hangi geçmiş bilgilerin saklanacağına, modele ne kadarının aktarılacağına ve ne zaman temizleneceğine karar veren daha geniş bir uygulama sorumluluğudur. Tüm geçmişi her çağrıda göndermek zorunlu değildir; uzun konuşmalarda son mesajları seçme veya özetleme gibi yöntemler kullanılabilir. Bu deneyde özetleme ya da kalıcı depolama uygulanmamıştır.

History içeriği yeni prompt ile birlikte modele aktarıldığından input token tüketimi konuşma ilerledikçe artabilir. Context window, modelin bir çağrıda işleyebileceği bağlamı sınırlar. Geçmişin kontrolsüz büyümesi, kullanılan altyapıya bağlı olarak bağlamın kırpılmasına, önemli bilgilerin kaybedilmesine veya çağrının başarısız olmasına neden olabilir. Bu deneyde context overflow ve history kaynaklı token artışı ayrıca ölçülmemiştir.

## 3. Stateless LLM ve Session Management

LLM inference işlemi temelde stateless çalışır: bir model çağrısının önceki çağrılardaki bilgileri otomatik olarak hatırladığı varsayılmaz. Önceki mesajların modele tekrar sunulması, modelin ağırlıklarının güncellenmesi veya kalıcı biçimde öğrenmesi anlamına gelmez.

`RunnableWithMessageHistory` ve `get_session_history(session_id)` kullanılarak iki ayrı oturum oluşturulmuştur. Her session ID kendi `InMemoryChatMessageHistory` nesnesine bağlanmıştır.

| Oturum | Belge | Hatırlanan toplam |
|---|---|---:|
| receipt_session_1 | train_281 | 10450 |
| receipt_session_2 | train_33 | 10200 |

Her iki oturum da kendi fişinin toplamını hatırlamıştır. Birinci oturumun history kaydı temizlendiğinde model önceki fiş bilgisine sahip olmadığını belirten bir cevap üretmiştir. İkinci oturumun dört mesajlık geçmişi korunmuştur.

Session ID, farklı kullanıcıların veya konuşmaların mesaj geçmişlerini birbirinden ayırmak için kullanılan uygulama düzeyinde bir anahtardır. Tek başına kimlik doğrulama ya da yetkilendirme mekanizması değildir. Deneyde kullanılan history nesneleri bellekte tutulduğu için süreç veya notebook kernel yeniden başlatıldığında kalıcılık sağlamaz.

ReceiptParse için bağımsız fiş extraction işlemlerinde history kullanılmaması tercih edilmiştir. Önceki fişin ürün ve tutar bilgilerinin yeni fişin extraction sonucunu etkilemesi istenmemektedir. History yönetimi bu günün ayrı öğrenme uygulamasıdır.

## 4. Invoke ve Streaming karşılaştırması

`invoke()` model cevabını tamamlandığında döndürür. `stream()` ise üretilen çıktı parçalarının tamamlanmasını beklemeden uygulamaya iletilmesini sağlar. Streaming parçaları bir listeye eklenmiş ve sonrasında birleştirilerek JSON parsing ve Pydantic validation gerçekleştirilmiştir.

Deneyde aynı Few-Shot chain ve `train_333` belgesi kullanılmıştır. İlk görünür çıktı süresi ve toplam çağrı süresi ayrı ayrı ölçülmüştür.

| Metrik | Invoke | Streaming |
|---|---:|---:|
| First Output Time (s) | 3.347201 | 0.035454 |
| Total Time (s) | 3.347201 | 3.102964 |
| JSON Valid | True | True |
| Schema Valid | True | True |

Invoke yönteminde uygulama ilk çıktıyı tamamlanmış cevapla birlikte aldığı için first output time ve total time eşit kaydedilmiştir. Streaming yönteminde ise ilk boş olmayan çıktı parçası geldiğinde süre ölçülmüştür; bu değer model düzeyindeki kesin time-to-first-token ölçümü değildir.

Kaydedilen karşılaştırmada streaming ilk görünür çıktı bekleme süresini yaklaşık %98.94, toplam çağrı süresini yaklaşık %7.30 azaltmıştır. Bu sonuç streaming'in her zaman daha hızlı inference yaptığı anlamına gelmez. Model yükleme durumu, cache, çalışma ortamı ve üretim uzunluğu süreleri etkileyebilir. Tek belge üzerindeki ölçüm genel bir performans benchmark'ı olarak değerlendirilmemelidir.

Structured extraction uygulamalarında tamamlanmamış JSON parçaları geçerli bir nesne olarak kabul edilmemelidir. Bu nedenle schema validation yalnızca tüm streaming çıktısı birleştirildikten sonra uygulanmıştır. Her iki çıktının şema açısından geçerli olması extraction doğruluğunun garantisi değildir.

**Çıktı:** `reports/streaming_comparison.csv`

## 5. Document Chunking

Chunking, uzun bir metni modelin işleyebileceği daha küçük parçalara ayırma işlemidir. Context window sınırının yönetilmesinde ve RAG uygulamalarında kullanılabilir. Ancak bilgi çıkarımı sırasında bir ürün adı ile fiyatının farklı parçalara düşmesi kaynak bağlamını bozabilir.

Development set içerisindeki 80 belge metin uzunluğu açısından incelenmiş, kelime sayısına göre en uzun üç belge seçilmiştir. Few-Shot örnekleri seçim dışında tutulmuştur.

| Document ID | Karakter | Kelime | Satır | Chunk sayısı | Chunk uzunlukları (karakter) |
|---|---:|---:|---:|---:|---|
| train_527 | 498 | 82 | 51 | 4 | 139, 147, 142, 105 |
| train_103 | 435 | 76 | 43 | 4 | 143, 147, 139, 27 |
| train_623 | 365 | 63 | 35 | 3 | 145, 146, 105 |
| Toplam | 1298 | 221 | 129 | 11 | — |

`RecursiveCharacterTextSplitter` yapılandırması:

- `chunk_size=150`
- `chunk_overlap=20`
- `length_function=len`
- `separators=["\n", " ", ""]`

Bu yapılandırmada chunk boyutu token değil karakter cinsindendir. Küçük chunk boyutu modelin tek seferde aldığı kaynak metni azaltır; buna karşılık bağlam kaybını, model çağrısı sayısını ve birleştirme maliyetini artırabilir.

Chunk overlap, sınırda bulunan bilgilerin sonraki parçaya aktarılmasına yardımcı olur. Ancak overlap bütün bilgi ilişkilerinin korunacağını garanti etmez. Örneğin `train_103` belgesindeki `AQUA 1 11,000` ifadesi iki parçada da yer almış ve iki ürün kaydı olarak çıkarılmıştır. `train_527` belgesinde ise fiyat ve ürün adı sınırlarında yanlış ilişkilendirmeler görülmüştür.

Üç belge toplam 11 parçaya ayrılmıştır. Parçalardaki toplam karakter sayısı 1385, orijinal metinlerin toplam karakter sayısı 1298'dir. Aradaki 87 karakterlik net artış yaklaşık %6.70'tir; ayırma ve boşluk işlemleri nedeniyle bu fark doğrudan gerçek overlap karakter sayısı olarak yorumlanmamalıdır.

## 6. Full Text ve Chunk-Based Extraction sonuçları

Full Text yönteminde her fiş tek çağrıda işlenmiştir. Chunk-Based yönteminde her parça aynı Few-Shot prompt ile ayrı ayrı işlenmiş, sonuçlar belge kimliğine göre birleştirilmiştir. Ürün listeleri birleştirilirken otomatik deduplication yapılmamıştır; aynı isimli ürünlerin gerçekten birden fazla kez satın alınmış olabileceği dikkate alınmıştır.

Finansal alanların birleştirilmesinde ilk null olmayan değer korunmuş, farklı değerler conflict olarak kaydedilmiştir. Parçaların genel toplamları birbirine eklenmemiştir.

`train_623` belgesinde dört finansal çakışma kaydedilmiştir. İlk birleştirmede subtotal ve total 495000 olarak bulunmuştur. Orijinal fiş metni kontrol edilerek subtotal 363750, total 441350 olacak şekilde manuel düzeltme yapılmıştır. Bu müdahale Chunk-Based sonuçlarının tamamen otomatik bir extraction deneyi olmadığını gösterir.

### 6.1 Genel karşılaştırma

| Metrik | Full Text | Chunk-Based |
|---|---:|---:|
| Model Call Count | 3 | 11 |
| Reference Item Count | 27 | 27 |
| Extracted Item Count | 28 | 43 |
| Total Exact Match | %66.67 | %100.00* |
| Line Total Exact Match | %37.04 | %48.15 |
| Total Input Tokens | 7415 | 24961 |
| Total Inference Time (s) | 40.570065 | 65.011876 |
| JSON Valid Rate (çağrı bazında) | %100 | %100 |

\* `train_623` total değeri manuel kaynak kontrolüyle düzeltilmiştir. Bu düzeltme yapılmadan önce Chunk-Based Total Exact Match de 2/3 (%66.67) seviyesindedir. Manuel inceleme süresi toplam inference time içinde ölçülmemiştir.

### 6.2 Belge bazında sonuçlar

| Belge | Referans ürün | Full Text ürün | Chunk-Based ürün | Full Text Line Match | Chunk-Based Line Match |
|---|---:|---:|---:|---:|---:|
| train_103 | 11 | 12 | 15 | 6/11 | 5/11 |
| train_527 | 9 | 8 | 18 | 2/9 | 2/9 |
| train_623 | 7 | 8 | 10 | 2/7 | 6/7 |
| Toplam | 27 | 28 | 43 | 10/27 | 13/27 |

Total Exact Match, normalize edilen model toplamlarının referans toplamlarla eşleştiği belge oranıdır. Line Total Exact Match için referans ana ürünlerin `price` alanları model çıktısındaki `line_total` alanlarıyla sıralarına göre karşılaştırılmıştır. Alt ürünler değerlendirmeye dahil edilmemiştir.

Positional Matching yönteminde eksik veya fazla ürünler sonraki eşleşmeleri kaydırabilir. Aynı tutarın yanlış ürünle eşleşmesi de başarılı olarak sayılabilir. Fazladan çıkarılan ürünler bu metrikte doğrudan cezalandırılmadığı için ürün sayısı ayrıca raporlanmıştır.

### 6.3 Yöntem seçimi

Chunk-Based yönteminde model çağrısı 3.67 katına, input token tüketimi yaklaşık 3.37 katına çıkmış; toplam inference süresi yaklaşık %60.25 artmıştır. Line Total Exact Match 11.11 yüzde puan yükselmiş olsa da yanlış ürünler, tekrarlar ve finansal çakışmalar oluşmuştur. Few-Shot örnekleri ve JSON şemasının her çağrıda tekrar gönderilmesi token artışının önemli nedenlerinden biridir.

Mevcut fişlerin kısa olması, deneyin maliyeti ve birleştirme hataları dikkate alınarak ReceiptParse için Full Text yaklaşımının korunması tercih edilmiştir. Bu karar üç development belgesine dayanır; tüm uzun belge veya RAG senaryolarına genellenemez.

**Çıktı:** `reports/chunking_comparison.csv`

## 7. Hallucination Detection ve Source Grounding

Hallucination, modelin kaynak tarafından desteklenmeyen bilgi üretmesi olarak ele alınmıştır. Kaynakta bulunan bir değerin yanlış alana yazılması ise Wrong Field Association hatasıdır. Eksik bilgi çıkarılması (omission) ayrı bir hata türüdür.

| Hata türü | Açıklama |
|---|---|
| Unsupported Product | Kaynakta bulunmayan ürün adı |
| Unsupported Amount | Kaynakta bulunmayan parasal değer |
| Unsupported Date | Kaynakta desteklenmeyen tarih |
| Unsupported Currency | Kaynakta desteklenmeyen para birimi |
| Wrong Field Association | Kaynak bilgisinin yanlış ürün veya finansal alanla ilişkilendirilmesi |

`validate_source_grounding(document_text, receipt)` fonksiyonu orijinal fiş transkripsiyonunu ve Pydantic ile doğrulanmış `ReceiptDocument` nesnesini girdi olarak alır. İşlem deterministiktir; yeni model çağrısı gerektirmez.

Ürün adları küçük harfe dönüştürülmüş, gereksiz boşluklar kaldırılmış ve kaynak metinde substring eşleşmesi aranmıştır. Parasal kontrol için regex ile sayısal ifadeler çıkarılmış, `normalize_amount()` fonksiyonu ile Decimal değerlerine dönüştürülmüş ve bir set içerisinde saklanmıştır. Kontrol kapsamındaki finansal alanlar `items.line_total`, `subtotal`, `tax` ve `total` olmuştur. Tarih ve para birimi için basit kaynak ifadesi kontrolü uygulanmıştır. `IDR` ile `Rp` ilişkisi dikkate alınmış; veri setinin ülke bilgisi tek başına para birimi kanıtı kabul edilmemiştir.

| Grounding Status | Anlamı |
|---|---|
| SUPPORTED | Fonksiyon değer için kaynakta eşleşme bulmuştur. |
| UNSUPPORTED | Kullanılan karşılaştırma yöntemi değer için kaynakta eşleşme bulamamıştır. |
| NOT_VERIFIABLE | Değer null, sayı formatı belirsiz veya güvenilir karşılaştırma yapılamamıştır. |

### 7.1 Kontrollü örnek uygulaması

Chicken Burger örneğinde kaynak metin 50000 satır tutarı ve 50000 genel toplam içermektedir. Temsili model çıktısı buna ek olarak French Fries, 15000 satır tutarı ve 65000 genel toplam üretmiştir.

| Durum | Gerçekleşen kontrol sayısı |
|---|---:|
| SUPPORTED | 2 |
| UNSUPPORTED | 3 |
| NOT_VERIFIABLE | 4 |
| Toplam | 9 |

French Fries, 15000 ve 65000 desteklenmeyen değer olarak belirlenmiştir. Bu uygulama fonksiyonun temel davranışını göstermiştir; ayrı otomatik test çalıştırması değildir.

### 7.2 Gerçek belgeler üzerinde uygulama

Salı günü kaydedilen `reports/prompt_predictions.jsonl` dosyasından 10 Few-Shot validation çıktısı alınmıştır. Kaynak metinler `input_df` içerisinden document ID ile eşleştirilmiş, kaydedilmiş çıktılara JSON parsing ve Pydantic validation uygulanmıştır. Ardından her belge için source grounding sonuçları oluşturulmuştur.

Sonuç tablosu `document_id`, `field`, `predicted_value` ve `grounding_status` alanlarından oluşan 96 satırlık bir DataFrame'dir. 10 belge için yeni inference yapılmamıştır.

**Çıktı:** `reports/source_grounding_results.csv`

## 8. Değerlendirme ve hata analizi

### 8.1 Source Grounding metrikleri

| Metrik | Gerçek sonuç |
|---|---:|
| Validation Documents | 10 |
| Total Checked Fields | 96 |
| Supported Fields | 63 |
| Unsupported Fields | 1 |
| Not Verifiable Fields | 32 |
| Verifiable Fields | 64 |
| Source Support Rate | 0.984375 (%98.44) |
| Unsupported Field Rate | 0.015625 (%1.56) |
| Yeni LLM çağrısı | 0 |

Formüller:

- Source Support Rate = Supported / (Supported + Unsupported) = 63 / 64
- Unsupported Field Rate = Unsupported / (Supported + Unsupported) = 1 / 64

`NOT_VERIFIABLE` sonuçları payda dışında ayrı raporlanmıştır. Payda sıfır olduğunda oran `None` olarak saklanır ve ekranda `NOT_CALCULABLE` gösterilir.

Source Support Rate, extraction accuracy değildir. Unsupported Field Rate ise kesin hallucination oranı olarak yorumlanamaz. Bu metrikler yalnızca uygulanan kaynak eşleştirme yönteminin sonuçlarıdır.

### 8.2 Manuel hata analizi

Üç validation belgesi farklı hata türlerini incelemek amacıyla seçilmiştir. Bu seçim rastgele değildir ve genel hata oranı tahmini için kullanılmamıştır.

#### validation_2 — Missing Information

Kaynakta `PB1: 1,818` ve `10% Tax Included` ifadeleri bulunmasına rağmen model `tax: null` döndürmüştür. Ürün adı, satır tutarı, subtotal ve total kaynakla uyumludur. Cash ve change değerleri de kaynakla uyumludur; ancak mevcut grounding fonksiyonunun kontrol kapsamına dahil değildir.

Grounding sonucu dört SUPPORTED, üç NOT_VERIFIABLE ve sıfır UNSUPPORTED kaydıdır. Vergi alanı NOT_VERIFIABLE olarak işaretlenmiştir; fonksiyon eksik vergi bilgisini hata olarak tespit edememiştir. Bu belge %100 Source Support Rate elde ederken eksik bilgi içerebilir.

#### validation_84 — Missing Product

Kaynakta `HAZELNUT CHOCO MT (R)` ürünü iki kez, `PEARL (R)` ise bir kez 4000 tutarla yer almaktadır. Model ikinci HAZELNUT kaydını çıkarmamıştır. PEARL bir ürün eklentisi olabilir; ikinci 24000 tutarın eksik olduğu sonucu değişmez.

- Kaynak satır toplamları: 24000 + 4000 + 24000 = 52000
- Model satır toplamları: 24000 + 4000 = 28000
- Model subtotal: 52000
- Eksik tutar: 24000

Çıkarılan ürün isimleri ve tutarlar kaynakta bulunmasına rağmen ürün kaydı eksiktir. Source Grounding bunu yakalayamamıştır. Önceki gün kullanılan subtotal consistency kontrolü ise 24000 farkı tespit etmiştir.

#### validation_35 — Unsupported Amount ve Wrong Field Association

Kaynakta ORIGINAL BREWED TEA için quantity 2 ve 46000 tutarı bulunmaktadır. Diğer ürün tutarları 76500, 82500 ve 56000'dir. Bu tutarların 46000 ile toplamı kaynak subtotal değeri olan 261000'i verir. Dolayısıyla 46000 satır toplamı olarak desteklenmektedir; ayrı bir birim fiyat açıkça gösterilmemiştir.

Model 46000 değerini birim fiyat olarak yorumlayıp 2 ile çarparak 92000 satır tutarı üretmiştir. `items.line_total = 92000` kaynak doğrulama fonksiyonu tarafından UNSUPPORTED olarak işaretlenmiştir.

Ayrıca kaynakta `SVC CHG 6% 15,660` ve `PB1 10% 27,666` ifadeleri bulunmasına rağmen model `tax: null` ve `discount_total: -27666` döndürmüştür. Kaynak finansal ilişkisi 261000 + 15660 + 27666 = 304326 şeklindedir. Verginin indirim olarak çıkarılması yanlış alan eşleştirmesidir. `discount_total` kontrol kapsamında olmadığı ve `tax` null olduğu için bu hata grounding tarafından tespit edilmemiştir. Birim fiyat da mevcut grounding kapsamına dahil değildir.

| Hata | Belge | Grounding tespiti |
|---|---|---|
| Eksik vergi bilgisi | validation_2 | Hayır |
| Eksik ürün kaydı | validation_84 | Hayır |
| Kaynakta bulunmayan 92000 satır tutarı | validation_35 | Evet |
| Yanlış birim fiyat eşleştirmesi | validation_35 | Hayır |
| Verginin indirim alanına atanması | validation_35 | Hayır |

İncelenen üç belgede kaynakta bulunmayan ürün adı gözlemlenmemiştir. Ancak bu sonuç diğer belgelerde de aynı durumun geçerli olduğunu kanıtlamaz.

### 8.3 Finansal tutarlılık kaynak doğruluğunu garanti eder mi?

Hayır. Bir model çıktısı JSON ve schema açısından geçerli olabilir, matematiksel olarak kendi içinde tutarlı olabilir; buna rağmen kaynakta olmayan tutarlar veya yanlış alan eşleştirmeleri içerebilir. `validation_35` örneğinde 2 × 46000 = 92000 matematiksel olarak doğru olsa da kaynak satır tutarı 46000'dir. Benzer şekilde `validation_84` örneğinde kaynakta bulunan değerler çıkarılmış olmasına rağmen bir ürün kaydı eksik kalmıştır.

JSON validation, schema validation, financial consistency ve source grounding birbirini tamamlayan kontrollerdir; hiçbirinin tek başına tamamen doğru ve eksiksiz extraction garantisi yoktur.

**Çıktı:** `reports/source_grounding_summary.csv`

## 9. Otomatik test sonuçları

Gün için tanımlanan beş otomatik test ayrı bir test çalıştırması olarak uygulanmamış ve bu rapor hazırlanırken test sonuçları paylaşılmamıştır. Yalnızca rapor hazırlanması istendiği için gerçekleşmemiş testlere PASS veya FAIL atanmamıştır.

| Test | Beklenen davranış | Otomatik test durumu |
|---|---|---|
| Session Isolation Test | İki session'ın mesaj geçmişi karışmaz. | NOT_RUN |
| Streaming Output Test | Birleştirilen çıktı JSON olarak ayrıştırılır. | NOT_RUN |
| Chunking Test | Chunk uzunlukları 150 karakter sınırını aşmaz. | NOT_RUN |
| Supported Field Test | Kaynakta bulunan değer SUPPORTED olur. | NOT_RUN |
| Unsupported Field Test | Kaynakta bulunmayan değer UNSUPPORTED olur. | NOT_RUN |

Gün içindeki uygulamalarda ayrı oturumların kendi toplamlarını hatırladığı, birleştirilmiş streaming çıktısının ayrıştırılabildiği, gözlemlenen 11 chunk'ın 150 karakter sınırını aşmadığı ve temsili grounding örneğinin beklenen durumları ürettiği görülmüştür. Bu gözlemler otomatik test sonucu yerine kullanılmamıştır.

`reports/day_04_test_results.csv` dosyası bu rapor kapsamında oluşturulmamıştır. Otomatik test başarı oranı hesaplanmamıştır.

## 10. Teknik öğrenimler ve sınırlamalar

- LLM'in stateless yapısı nedeniyle konuşma geçmişi uygulama katmanında yönetilmelidir. Session ID ile farklı konuşmalar ayrılabilir, ancak uygulamada kalıcılık ve erişim güvenliği ayrı konulardır.
- History büyüdükçe input token tüketimi ve context window üzerindeki yük artabilir. Bu etkiler deneyde nicel olarak ölçülmemiştir.
- Streaming ilk görünür çıktının daha erken alınmasına yardımcı olur; toplam inference süresini her koşulda azaltmaz. Structured JSON doğrulaması streaming tamamlandıktan sonra yapılmalıdır.
- Chunking uzun belgelerde yararlı olabilir fakat küçük chunk'lar ve overlap yanlış ürün-fiyat ilişkileri, tekrarlar ve conflict oluşturabilir. Mevcut üç belgeli karşılaştırmada Chunk-Based yöntem daha yüksek token tüketimi ve daha uzun çağrı süresi üretmiştir.
- Chunk-Based Total Exact Match sonucuna manuel düzeltme dahildir. Bu sonuç otomatik yöntem üstünlüğü olarak sunulmamalıdır. Positional Matching de yanlış ilişkilendirmeleri ve fazladan ürünleri tam ölçmez.
- Basit grounding sayının kaynakta bulunmasını kontrol eder; miktar, yüzde veya başka bir finansal alanın sayısını yanlışlıkla parasal destek olarak kabul edebilir. Ürün adı substring eşleşmesi de yanlış pozitif veya yanlış negatif oluşturabilir.
- Grounding kapsamında quantity, unit_price, discount_total, service_charge ve payment alanları bulunmamaktadır. Tarih ve para birimi eşleştirmesi sınırlıdır. Virgüllü değerlerde veri setinin bilinen binlik ayırıcı biçimi esas alınmıştır; bu yaklaşım farklı yerel sayı formatlarına doğrudan genellenemez. Bazı belirsiz sayı biçimleri eşleşmeyen tutarların NOT_VERIFIABLE olmasına neden olabilir.
- Source Grounding eksik ürünleri, eksik alanları, tekrarları ve yanlış alan ilişkilerini güvenilir biçimde tespit edemez. Yüksek Source Support Rate, kaynak doğruluğu veya extraction completeness garantisi değildir.
- Source Grounding bağımsız bir notebook fonksiyonu olarak uygulanmıştır; mevcut extraction pipeline ve review decision katmanına entegrasyonu bu günün kapsamında gerçekleştirilmemiştir.
- Değerlendirme yalnızca üç development belgesi ve önceki 10 validation çıktısı ile sınırlıdır. Kaynak metinler veri setinin transkripsiyonlarından geldiğinden gerçek OCR hatalarına karşı dayanıklılık ölçülmemiştir.

### Sonuç

Perşembe günü planlanan memory management, stateless LLM, session management, streaming, document chunking, hallucination detection ve source grounding öğrenme konuları uygulamalı olarak ele alınmıştır. Source Grounding değerlendirmesinde 10 validation belgesindeki 96 kontrolün 63'ü SUPPORTED, biri UNSUPPORTED ve 32'si NOT_VERIFIABLE olarak sonuçlanmıştır. Manuel inceleme, kaynak desteği ile doğruluk ve eksiksizlik arasındaki farkı göstermiştir.

ReceiptParse için mevcut kısa fişlerde Full Text extraction yaklaşımının korunması ve farklı doğrulama katmanlarının birbirini tamamlaması temel teknik kararlar olarak belirlenmiştir.

### Günün çıktı dosyaları

| Dosya | Durum |
|---|---|
| `notebooks/04_memory_streaming_chunking.ipynb` | Uygulama çıktıları incelendi. |
| `reports/streaming_comparison.csv` | Kaydedildiği bildirilen karşılaştırma. |
| `reports/chunking_comparison.csv` | Sonuç DataFrame'i doğrulandı; dosya kaydı ayrıca teyit edilmedi. |
| `reports/source_grounding_results.csv` | Sonuç DataFrame'i doğrulandı; dosya kaydı ayrıca teyit edilmedi. |
| `reports/source_grounding_summary.csv` | Sonuç DataFrame'i doğrulandı; dosya kaydı ayrıca teyit edilmedi. |
| `reports/day_04_test_results.csv` | Oluşturulmadı; otomatik testler çalıştırılmadı. |
| `reports/day_04_memory_streaming_chunking.md` | Teknik rapor hazırlandı. |

GitHub commit veya push işlemi bu rapor kapsamında gerçekleştirilmemiştir.
