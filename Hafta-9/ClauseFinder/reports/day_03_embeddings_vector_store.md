# ClauseFinder TR — Day 03: Embeddings, Vector Store & Retrieval Evaluation

**Tarih:** 9 Aralık 2026  
**Hafta:** 9 — Retrieval Augmented Generation (RAG)  
**Seviye:** Junior+ / Mid-Level

## 1. Günün amacı

Bugünün amacı Türkçe sözleşme parçalarını dense embedding vektörlerine dönüştürmek, FAISS ile aranabilir bir bilgi tabanı oluşturmak ve dört chunking konfigürasyonunun retrieval performansını karşılaştırmaktır. Pazartesi oluşturulan veri ayrımı ve salı üretilen chunk dosyaları değiştirilmeden kullanılmıştır. LLM ile cevap üretimi bu çalışmanın kapsamında değildir.

## 2. Embedding ve Dense Vector kavramları

Embedding, metni anlamsal özelliklerini temsil eden sayısal bir vektöre dönüştürür. Token ID, tokenizer sözlüğündeki bir token'ın kimliğidir; tek başına anlamsal benzerliği ifade etmez. Embedding ise öğrenilmiş bir sayısal temsildir.

Dense embedding, boyutlarının çoğu sıfır olmayan yoğun bir vektördür. Sparse embedding ise çoğu bileşeni sıfır olan seyrek bir temsildir. BGE-M3'ün yalnızca dense özelliği kullanılmıştır. Farklı uzunluklardaki metinler aynı 1024 boyutlu vektörle temsil edilebilir; token sayısı embedding boyutunu belirlemez.

## 3. BGE-M3 model konfigürasyonu

| Parametre | Değer |
|---|---|
| Model | BAAI/bge-m3 |
| Dil desteği | Çok dilli, Türkçe dahil |
| Embedding boyutu | 1024 |
| Modelin desteklediği maksimum uzunluk | 8192 token |
| Batch size | 16 |
| Normalize embeddings | True |
| Veri tipi | float32 |
| Retrieval türü | Dense |
| Fine-tuning | Hayır |
| Çalışma ortamı | Yerel model |

Model bir kez yüklenmiş ve bütün konfigürasyonlarda aynı nesne kullanılmıştır. Corpus vektörleri yeniden üretilmeden FAISS'e aktarılmıştır.

## 4. Vektör normalizasyonu

L2 normalizasyonu bir vektörü kendi Öklid normuna bölerek birim uzunluğa getirir. Vektörün boyutunu değiştirmez. Dört örnek metnin normları yaklaşık 1 olarak hesaplanmıştır. Otomatik testlerde 1102 corpus ve 220 sorgu vektörünün normları ayrı ayrı 1e-6 mutlak toleransla doğrulanmıştır.

## 5. Cosine Similarity ve Euclidean Distance

Cosine Similarity iki vektörün açısal benzerliğini, Euclidean Distance ise aralarındaki doğrudan uzaklığı ölçer. Normalize edilmiş vektörlerde dot product, cosine similarity ile eşdeğerdir. Birim vektörler için d(A,B) = sqrt(2 - 2*cos(A,B)) ilişkisi geçerlidir. Eşit skorlar ve sayısal hassasiyet dışında iki yöntem aynı sıralamayı üretir.

Dört örnek metnin benzerlik matrisi 4×4 boyutunda, simetrik ve köşegen değerleri yaklaşık 1 olarak elde edilmiştir. Fesih konulu ilk iki metnin benzerliği 0,8079'dur.

"Bir sözleşme nasıl sona erdirilebilir?" sorgusunun sonuçları:

| Rank | Metin | Cosine Similarity | Euclidean Distance |
|---:|---|---:|---:|
| 1 | Text 2 | 0,7546 | 0,7006 |
| 2 | Text 1 | 0,6576 | 0,8276 |
| 3 | Text 3 | 0,4616 | 1,0377 |
| 4 | Text 4 | 0,3972 | 1,0980 |

İki sıralama da [1, 0, 2, 3] indeks dizisini üretmiştir. Semantic Search, yalnızca kelime eşleşmesine dayanan keyword search'ten farklı olarak metinlerin öğrenilmiş anlamsal temsillerini karşılaştırır. Yüksek similarity skoru cevap doğruluğunun olasılığı değildir.

## 6. FAISS Vector Store ve Retriever

FAISS bir embedding modeli değil, vektör indeksleme ve benzerlik arama kütüphanesidir. IndexFlatIP ile bütün indeks vektörleri üzerinde exact search gerçekleştirilmiştir. Normalize edilmiş sorgu ve corpus vektörleri nedeniyle ham inner product skorları cosine similarity ile eşdeğerdir.

Vector Index sayısal vektörleri ararken LangChain Vector Store ayrıca metinleri, metadata bilgilerini ve indeks-kayıt eşleştirmelerini yönetir. Geleneksel veritabanları ağırlıklı olarak yapılandırılmış sorgular ve filtreleme için kullanılır; uygun özelliklerle onlar da vektör araması yapabilir. Retriever ise ilgili kaynakları getiren RAG bileşenidir ve Vector Store'u arama altyapısı olarak kullanabilir.

Dört bağımsız Vector Store, mevcut embedding'ler kullanılarak oluşturulmuştur. Her Document için chunk_id, parent_corpus_id, document_name, chunk_index ve token_count korunmuştur. 1102 kaydın metadata ve kaynak metin kontrolleri başarılıdır. Sorular ve gold etiketleri indekse eklenmemiştir.

İlk development sorgusunda doğru kaynak birinci sırada 0,7086 similarity skoru ile bulunmuştur. similarity_search(), similarity_search_with_score() ve retriever.invoke() aynı beş kaynağı aynı sırada döndürmüştür.

## 7. Dört chunking konfigürasyonunun embedding sonuçları

| Metrik | Original | 250 | 500 | 750 |
|---|---:|---:|---:|---:|
| Chunk sayısı | 272 | 285 | 273 | 272 |
| Embedding boyutu | 1024 | 1024 | 1024 | 1024 |
| Embedding süresi (sn) | 2,9523 | 2,6298 | 2,8084 | 2,8861 |
| Ortalama L2 normu | 1,0 | 1,0 | 1,0 | 1,0 |
| Embedding belleği (MiB) | 1,0625 | 1,1133 | 1,0664 | 1,0625 |

Toplam 1102 embedding üretilmiş, yaklaşık 4,3047 MiB dizi belleği kullanılmıştır. Süreler model yüklemesini içermez ve tek ölçüme dayanır. Bellek değerleri model ağırlıklarını veya Vector Store'un toplam belleğini kapsamaz.

## 8. Retrieval Evaluation ve Recall@5

157 development ve 63 validation sorusu kullanılmıştır. 220 sorgu bir kez vektörize edilmiş ve dört konfigürasyonda ortak kullanılarak 880 değerlendirme gerçekleştirilmiştir. 272 kaynak parçanın tamamı bilgi tabanında kalmış, final test soruları değerlendirmeye ve konfigürasyon seçimine dahil edilmemiştir.

Recall@K, ilk K chunk'ın benzersiz parent kimlikleri ile ilgili parent kimliklerinin kesişim sayısının ilgili parent sayısına oranıdır. Bir parent'ın birden fazla chunk'ı doğru kaynak sayısını artırmaz; ilk beş chunk'ın sıralaması korunur. Her sorguda bir etiketli gold kaynak olduğundan Recall@K ve Hit Rate@K eşdeğerdir.

Reciprocal Rank@5, ilk ilgili kaynağın sırasının tersidir; ilk beşte kaynak yoksa 0'dır. MRR@5 bu değerlerin sorgular üzerindeki ortalamasıdır. Recall@5 kaynağın bulunmasını, MRR@5 ise ilk ilgili kaynağın ne kadar üst sırada olduğunu ölçer.

Top-K arttığında ilgili kaynağı bulma olasılığı artabilir; ancak gereksiz bağlam, token tüketimi ve cevap üretim maliyeti de artabilir. Bu deneylerde K=5 sabit tutulmuştur.

## 9. Development ve Validation sonuçları

### Development — 157 soru

| Metrik | Original | 250 | 500 | 750 |
|---|---:|---:|---:|---:|
| Recall@1 | 0,757962 | 0,764331 | 0,757962 | 0,757962 |
| Recall@3 | 0,929936 | 0,929936 | 0,929936 | 0,929936 |
| Recall@5 | 0,968153 | 0,968153 | 0,968153 | 0,968153 |
| MRR@5 | 0,848301 | 0,850425 | 0,848301 | 0,848301 |
| Missed Queries | 5 | 5 | 5 | 5 |

### Validation — 63 soru

| Metrik | Original | 250 | 500 | 750 |
|---|---:|---:|---:|---:|
| Recall@1 | 0,809524 | 0,809524 | 0,809524 | 0,809524 |
| Recall@3 | 0,968254 | 0,968254 | 0,968254 | 0,968254 |
| Recall@5 | 1,0 | 1,0 | 1,0 | 1,0 |
| MRR@5 | 0,889947 | 0,889947 | 0,889947 | 0,889947 |
| Missed Queries | 0 | 0 | 0 | 0 |
| Ortalama arama süresi (ms) | 0,022 | 0,028 | 0,025 | 0,026 |

Development setinde 152/157, validation setinde 63/63 sorunun gold kaynağı ilk beşte bulunmuştur. 250 konfigürasyonu development MRR'da küçük bir iyileşme sağlasa da validation performansını artırmamıştır. Corpus kaynaklarının 260/272'sinin (%95,59) 250 token veya altında olması, konfigürasyonlar arasındaki küçük farkları açıklamaya yardımcı olmaktadır.

Arama süreleri yalnızca önceden hesaplanmış sorgu vektörüyle FAISS index.search() çağrısını kapsar; embedding üretimi, metadata erişimi ve LLM işlemleri dahil değildir. Bu küçük süre farklarından kesin hız üstünlüğü çıkarılamaz.

## 10. Manuel hata analizi

Validation setinde Recall@5 başarısızlığı bulunmadığından en düşük sıralı beş başarılı sorgu incelenmiştir.

| Soru | Gold Rank | Top-1 Similarity | Kategori |
|---|---:|---:|---|
| Bu anlaşma ne zaman imzalandı? | 5 | 0,613565 | Alternative Relevant Source |
| Satıcının bu anlaşmadaki yükümlülüğü nedir? | 5 | 0,630849 | Ambiguous Query |
| Faturaya itiraz etmek için ne kadar sürem var? | 3 | 0,770672 | Similar Contract Clauses |
| Faturalar ne zaman ödenir? | 3 | 0,712464 | Ambiguous Query |
| Faturaya itiraz süresi ne kadardır? | 2 | 0,766493 | Similar Contract Clauses |

İlk örnekte gold olmayan üst sıradaki kaynak da imza tarihini desteklemektedir. Satıcının yükümlülüğü ve fatura ödeme tarihi soruları hangi hükmün kastedildiğini açıkça belirtmemektedir. İtiraz süresine ilişkin iki örnekte, beş günlük itiraz süresi ile itiraz sonrası beş iş günlük uyuşmazlık çözüm süreci sıralamada karıştırılmıştır.

Beş örnekte iki Similar Contract Clauses, iki Ambiguous Query ve bir Alternative Relevant Source kategorisi belirlenmiştir. Bu dağılım yalnızca seçilen örneklere aittir; tüm sorgulara genellenemez. Gold olmayan kaynaklar otomatik olarak ilgisiz kabul edilmemiştir.

## 11. En iyi konfigürasyonun seçilmesi

Seçim sırasıyla validation Recall@5, validation MRR@5, daha az chunk ve son eşitlikte Original önceliği üzerinden yapılmıştır. Dört konfigürasyonun ilk iki metriği eşittir. Original ve 750, 272 chunk ile en az parçaya sahip olduğundan son kriterle Original seçilmiştir.

| Parametre | Seçilen değer |
|---|---|
| Configuration | original |
| Chunk Size | null (yeniden parçalama yok) |
| Chunk Overlap | 0 |
| Index Type | IndexFlatIP |
| Similarity Metric | Cosine via Inner Product |
| Top-K | 5 |
| Validation Recall@5 | 1,0 |
| Validation MRR@5 | 0,8899470899470899 |

Final test üzerinden parametre seçimi yapılması bağımsız performans tahminini zayıflatacağı için bu aşamada final test kullanılmamıştır. Original tercihi bu veri setindeki sonuçlara özeldir; chunking'in genel olarak gereksiz olduğunu göstermez.

Seçilen Vector Store için `vector_store/index.faiss`, `vector_store/index.pkl` ve `configs/retrieval_config.json` kayıt hedefleridir. JSON içeriği doğrulanmıştır; bu üç dosyanın fiziksel olarak diskte bulunduğu paylaşılan çıktılardan ayrıca doğrulanmamıştır. Yalnızca güvenilir, kendi ürettiğimiz pickle dosyası kullanılmalıdır.

## 12. Otomatik testler ve sistem sınırlamaları

| Test | Sonuç |
|---|---|
| Embedding Integrity Test | PASS |
| Vector Normalization Test | PASS |
| Vector Store Integrity Test | PASS |
| Retrieval Output Test | PASS |
| Evaluation Metric Test | PASS |

Beş testin tamamı başarılıdır (%100). Retrieval Output Test, diskteki 880 değerlendirme kaydının split ve chunk-parent bütünlüğünü doğrulamıştır. Kontrollü dört metrik örneğinde beklenen MRR@5 değeri 0,383333'tür.

Sistem sınırlamaları: Veri seti küçük ve önceden parçalanmıştır; validation yalnızca 63 soru ve tek sözleşme grubundan oluşur. Her sorgunun tek pozitif referansı olması alternatif doğru kaynakları metrik dışında bırakabilir. Parent seviyesinde doğru kaynak bulunması, yeterli kanıtın tek bir chunk içinde bulunmasını garanti etmez. Pazartesi split öncesi manuel veri incelemesinde daha sonra final test grubuna atanan bazı örnekler görülmüştür; bu nedenle final test tamamen görülmemiş veri olarak nitelendirilmemelidir. Çarşamba günkü değerlendirme ve seçimde final test kullanılmamıştır. Similarity threshold, abstention, cevap doğruluğu ve faithfulness henüz değerlendirilmemiştir.

Sonuç olarak ClauseFinder TR'nin retrieval bileşeni çalışır durumdadır. Validation Recall@5 %100, MRR@5 0,889947 ve otomatik test başarısı %100 olarak ölçülmüştür. Bu değerler LLM cevap doğruluğu veya bütün Türkçe sözleşmelerde genelleme başarısı anlamına gelmez.
