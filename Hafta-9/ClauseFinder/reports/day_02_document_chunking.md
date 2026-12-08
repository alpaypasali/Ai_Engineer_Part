# ClauseFinder — Gün 2: Document Chunking

**Tarih:** 8 Aralık 2026 | **Hafta:** 9 | **Ana konu:** RAG  
**Notebook:** `notebooks/02_document_chunking.ipynb`

## 1. Günün amacı

Bugün Türkçe sözleşme parçalarını embedding ve retrieval aşamalarına hazırladık. Karakter ve token tabanlı parçalama yöntemlerini karşılaştırdık; farklı chunk boyutlarının kaynak bütünlüğüne, toplam token miktarına ve cevap kanıtının korunmasına etkisini inceledik.

RAG sisteminde chunking, uzun metinlerin modelin giriş sınırlarına uygun, daha hassas aranabilir parçalar halinde işlenmesini sağlar. Çok fazla ilgisiz bilgiyi aynı bağlama dahil etmemek de amaçlardan biridir. Ancak zaten parçalanmış bir veri setini yeniden bölmek her zaman faydalı değildir.

Pazartesi oluşturulan corpus, queries, ground truth ve split manifest dosyaları kullanıldı. Yeni veri indirilmedi ve veri ayrımı değiştirilmedi. Development, validation ve final test grupları sırasıyla 157, 63 ve 52 soru içeriyor. Sabit bilgi tabanında 272 kaynak parçasının tamamı yer alacak.

## 2. LangChain Document ve Metadata

Corpus kayıtları LangChain `Document` nesnelerine dönüştürüldü. `page_content` sözleşme metnini, `metadata` ise kaynağın `corpus_id` ve `document_name` bilgilerini tutuyor.

| Kontrol | Sonuç |
|---|---:|
| Document sayısı | 272 |
| Benzersiz corpus ID | 272 |
| Boş Document | 0 |
| Metadata içeren Document | 272 |

Document kaynak metni taşıyan veri yapısıdır; chunk ise kaynak metinden elde edilen bir parçadır. LangChain'de chunk'lar da Document nesneleri olarak temsil edilebilir. Bu projede parent document bir tam sözleşme değil, veri setindeki orijinal corpus parçasıdır.

Kaynak kimliği korunarak retrieval sonuçlarının Ground Truth ile karşılaştırılması ve kullanıcıya kaynak gösterilmesi mümkün hale gelir. `document_name` sözleşme türünü belirtir; tam sözleşme kimliği, sayfa veya madde numarası doğrulanmış değildir. Sorular, Qrels eşleşmeleri ve relevance etiketleri Document nesnelerine eklenmedi.

## 3. Tokenization ve token uzunluğu analizi

Token uzunluğu ölçümü için `BAAI/bge-m3` tokenizer kullanıldı. Bu seçim Türkçe dahil çok dilli metinler ve planlanan 250/500/750 token deneyleri için yapıldı. Modelin belirtilen maksimum giriş uzunluğu 8192 token, dense embedding boyutu 1024'tür. Bugün yalnızca tokenizer kullanıldı; model ağırlıkları yüklenmedi ve embedding üretilmedi. Tokenizer sınıfı, vocabulary boyutu, revision ve maksimum uzunluk çıktısı ayrıca doğrulanamadı.

Token sayımı `add_special_tokens=False` ve `truncation=False` ile yapıldı. Böylece metin kesilmeden ve özel tokenlar eklenmeden aynı ölçüm yöntemi tüm deneylerde kullanıldı.

Örnek: “Sözleşmenin feshedilmesi durumunda tarafların yükümlülükleri devam eder.”

- Karakter: 72, kelime: 7, token: 14.
- `Sözleşmenin` → `▁Sözleşme`, `nin`
- `feshedilmesi` → `▁fe`, `shed`, `ilmesi`
- `yükümlülükleri` → `▁yükümlü`, `lük`, `leri`

Bir kelime her zaman bir token değildir. Türkçedeki ekler ve tokenizer'ın öğrenilmiş kelime altı birimleri nedeniyle bir kelime birden fazla tokena ayrılabilir. `▁` işareti boşluk/kelime başlangıcı sınırını temsil eder.

| İstatistik | Token |
|---|---:|
| Minimum | 10 |
| Maximum | 576 |
| Mean | 97,9265 |
| Median | 78 |
| Standard Deviation | 74,8933 |
| P95 | 235,90 |
| Total Tokens | 26.636 |

| Token aralığı | Kaynak sayısı | Oran |
|---|---:|---:|
| 1–250 | 260 | %95,59 |
| 251–500 | 11 | %4,04 |
| 501–750 | 1 | %0,37 |
| 751+ | 0 | %0 |

Dağılım sağa çarpıktır. Kaynakların büyük çoğunluğu zaten kısa olduğundan, 250 token sınırını yalnızca 12 kaynak aşmaktadır. Toplam token/kelime oranı yaklaşık 1,84'tür.

![Token uzunluğu dağılımı](../figures/token_length_distribution.png)

## 4. Character ve Recursive Splitting

Development grubundaki karakter bakımından en uzun kaynak üzerinde 150 karakter, overlap=0 ile iki yöntem karşılaştırıldı.

| Özellik | CharacterTextSplitter | RecursiveCharacterTextSplitter |
|---|---:|---:|
| Chunk sayısı | 12 | 13 |
| Maksimum karakter | 150 | 149 |
| Cümle bütünlüğü | Zayıf | Zayıf |
| Okunabilirlik | Kısmi | Kısmi |

CharacterTextSplitter verilen boşluk ayırıcısına göre metni böler ve parçaları hedef uzunluğa uygun şekilde birleştirir. RecursiveCharacterTextSplitter ise sırasıyla paragraf (`\n\n`), satır sonu (`\n`), boşluk (` `) ve karakter (`""`) sınırlarını kullanarak daha küçük birimlere inmeye çalışır. İki yöntemin ayırıcıları koruma ve birleştirme davranışı farklı olabilir. Recursive yöntem anlamsal veya cümle bütünlüğünü garanti etmez.

Gerçek deneyde Recursive yönteminin son chunk'ı yalnızca “düşülmeyecektir.” ifadesini içerdi (16 karakter). Hukuki hükmün olumsuzluk kısmı önceki bağlamdan ayrıldı. Bu örnekte Recursive yöntemin daha iyi olduğu sonucuna varılamaz.

Character-Based Chunking uzunluğu karakter sayısıyla, Token-Based Chunking ise tokenizer'ın ürettiği token sayısıyla ölçer. Token sınırı modelin giriş kapasitesiyle daha doğrudan ilişkilidir. Uyguladığımız token tabanlı recursive yöntem, metni yine ayırıcılardan böler fakat uzunluğu `length_function=count_tokens` ile hesaplar.

## 5. Chunk Size ve Chunk Overlap

Chunk size metin parçasının hedef maksimum uzunluğunu belirler. Çok küçük chunk'lar şart, istisna, özne ve sonuç gibi ilişkili bilgileri ayırabilir; çok büyük chunk'lar ise farklı konuları bir araya getirerek arama hassasiyetini azaltabilir ve LLM'e gereksiz bağlam gönderebilir.

Chunk overlap, komşu parçalarda ortak içerik bırakarak parçalama sınırındaki bağlam kaybını azaltmayı amaçlar. Her sınırda hedef overlap değerinin birebir gerçekleşmesi zorunlu değildir.

Aynı development metninde recursive yöntem ve 150 karakter sınırı ile şu sonuçlar elde edildi:

| Overlap (karakter) | Chunk sayısı | Maksimum karakter | Toplam karakter |
|---:|---:|---:|---:|
| 0 | 13 | 149 | 1.759 |
| 25 | 15 | 149 | 2.074 |
| 50 | 18 | 149 | 2.536 |

Overlap 0'dan 50'ye çıktığında chunk sayısı %38,46, toplam karakter miktarı %44,17 arttı. Bu artış doğrudan token artışı olarak yorumlanamaz. Yüksek overlap daha fazla tekrarlı içerik, embedding işlem yükü ve vektör depolaması oluşturabilir; retrieved chunk'lar LLM'e birlikte verilirse context token tüketimini de artırabilir. Vektörün boyutu değişmez, vektör sayısı değişebilir.

Development grubundaki token bakımından en uzun üç kaynak ayrıca 250 token / 50 token overlap ile parçalandı. 3 kaynaktan 6 chunk oluştu (249, 218, 249, 147, 250, 68 token); tümü sınır içinde kaldı ve kaynak metadata bilgileri korundu. `split_documents()` bu metadata'yı alt Document nesnelerine taşıdı.

## 6. Original, 250, 500 ve 750 token deneyleri

272 kaynağın tamamı her konfigürasyonda bağımsız olarak işlendi. Farklı corpus parçaları birleştirilmedi. Orijinal sözleşme sırası doğrulanmadığından böyle bir birleştirme yapay bağlam oluşturabilirdi.

| Konfigürasyon | Chunk size | Overlap | Yöntem |
|---|---|---:|---|
| original | Sınır yok | 0 | Yeniden parçalama yok |
| 250 | 250 token | 50 token | Recursive |
| 500 | 500 token | 50 token | Recursive |
| 750 | 750 token | 50 token | Recursive |

Recursive deneylerinde tokenizer, corpus, separator sırası ve overlap sabit tutuldu. Böylece chunk size etkisi karşılaştırılabildi. Original, yeniden parçalamanın faydasını ölçmek için baseline olarak kullanıldı.

Her kayıt `chunk_id`, `parent_corpus_id`, `document_name`, `chunk_index`, `chunk_size`, `token_count` ve `text` alanlarını içeriyor. Chunk ID biçimi `{parent_corpus_id}_{configuration}_{chunk_index:03d}` olarak belirlendi. `parent_corpus_id` kaynak ilişkisini, `chunk_index` kaynak içindeki sıra bilgisini koruyor.

## 7. Deney sonuçlarının karşılaştırılması

| Metrik | Original | 250 | 500 | 750 |
|---|---:|---:|---:|---:|
| Original Corpus Count | 272 | 272 | 272 | 272 |
| Total Chunk Count | 272 | 285 | 273 | 272 |
| Split Document Count | 0 | 12 | 1 | 0 |
| Mean Chunk Tokens | 97,9265 | 95,7228 | 97,7509 | 97,9265 |
| Median Chunk Tokens | 78 | 81 | 78 | 78 |
| Maximum Chunk Tokens | 576 | 250 | 497 | 576 |
| Total Tokens | 26.636 | 27.281 | 26.686 | 26.636 |
| Token Overhead | %0 | %2,4215 | %0,1877 | %0 |
| Parent Coverage | %100 | %100 | %100 | %100 |

**Token Overhead** = (Chunk Tokens − Original Tokens) / Original Tokens × 100. Bu metrik yalnızca overlap değil, splitting ve tokenization kaynaklı net token değişimini ölçer. 250 konfigürasyonu 645, 500 konfigürasyonu 50 ek token üretti.

**Parent Coverage** = Temsil edilen orijinal kaynak sayısı / 272 × 100. Dört konfigürasyonda da bütün kaynaklar en az bir chunk ile temsil edildi.

250 deneyinde 11 kaynak iki, bir kaynak üç parçaya ayrıldı; 13 ek chunk oluştu. 500 deneyinde yalnızca bir kaynak bölündü. 750 deneyinde hiç kaynak bölünmedi. Original ve 750 aynı özet istatistikleri üretti; ancak bütün metinlerin birebir eşitliği ayrıca test edilmedi.

Önceden parçalanmış bir veri setini yeniden bölmenin her zaman yararlı olmadığı bu deneyde açıkça görülüyor. 250 sınırı bile ortalama uzunluğu yalnızca yaklaşık %2,25 azalttı. En iyi konfigürasyon henüz seçilmedi; seçim retrieval performansı üzerinden yapılacak.

Chunking metin parçaları üretir; embedding ise bu metinleri sayısal vektörlere dönüştürerek anlamsal benzerlik aramasına imkan sağlar. Daha çok chunk oluşturmak daha iyi embedding veya retrieval başarısı anlamına gelmez.

![Chunking karşılaştırması](../figures/chunking_comparison.png)

## 8. Gold Evidence Mapping

Pazartesi oluşturulan Ground Truth tablosu, soru kimliğini referans corpus kimliğiyle eşleştiriyordu. Bugün bu ilişkiyi parent-child yapısına genişlettik.

- Corpus-to-Chunk Mapping: 1.102 satır, 5 sütun.
- Pozitif Gold Query tablosu: 272 satır, 3 sütun.
- Query-to-Chunk Mapping: 1.102 satır, 5 sütun.

| Konfigürasyon | Benzersiz soru | Benzersiz gold corpus | Aday chunk |
|---|---:|---:|---:|
| original | 272 | 272 | 272 |
| 250 | 272 | 272 | 285 |
| 500 | 272 | 272 | 273 |
| 750 | 272 | 272 | 272 |

`candidate_chunk_id` referans corpus'tan türetilmiş aday parçayı ifade eder. Bu parçanın doğru parent'a ait olması, soruyu cevaplamak için yeterli kanıt içerdiğini kanıtlamaz. Veri setinde doğrulanmış chunk düzeyinde answer span etiketleri yoktur.

Mapping yalnızca değerlendirme için kullanılacaktır; soru ve referans eşleşmeleri embedding girdisine veya Vector Store'a eklenmeyecektir. Final test eşleştirmeleri yapısal olarak üretildi ve bugün metinleri manuel olarak incelenmedi.

## 9. Evidence Coverage ve hata analizi

250 token sınırında bölünmüş 12 kaynaktan üçü development grubuna aitti. Üç uygun soru da manuel olarak incelendi. Her konfigürasyonda en az bir chunk'ın yeterli cevap kanıtını taşıyıp taşımadığı değerlendirildi.

| Soru konusu | Original | 250 | 500 | 750 |
|---|---|---|---|---|
| Mücbir sebepler nedeniyle yapım süreleri | YES | YES | YES | YES |
| Geçici kabul şartları | YES | YES | YES | YES |
| Taahhütlerin yerine getirilmemesi durumunda İdarenin adımları | YES | PARTIAL | YES | YES |

İlk sorunun karşılıklı mutabakat ve işin yapılabilirliğiyle ilgili cevabı 250 konfigürasyonunun ilk chunk'ında korunmuştur. İkinci soruda geçici kabulün %95 gerçekleşme, kalan kusurların işletmeye engel olmaması, tefriş, ekipman ve tutanak şartları da ilk chunk'ta korunmuştur.

Üçüncü soruda (`query_id=6917a8059cfc188fb24d1108`, `corpus_id=69172119fe9090931bb82535`) 417 tokenlık kaynak, 249 ve 218 tokenlık iki chunk'a ayrıldı. İlk chunk 30 günlük ihtar ve 60 günlük giderme sürecine ilişkin bilgileri, ikinci chunk düzeltme programı, 12 aylık gecikme koşulu ve işletme süresine ilişkin hüküm ve istisnaları taşıyor. Sorunun kapsamı sürecin tamamı olarak değerlendirildiği için tek bir chunk yeterli sayılmadı ve sonuç PARTIAL olarak kaydedildi. İki chunk birlikte getirilirse yeterli kanıt sağlanabilir.

**Evidence Coverage** = YES / (YES + PARTIAL + NO) × 100. NOT_VERIFIABLE örnekleri payda dışında tutulur.

| Konfigürasyon | YES | PARTIAL | NO | NOT_VERIFIABLE | Evidence Coverage |
|---|---:|---:|---:|---:|---:|
| original | 3 | 0 | 0 | 0 | %100 |
| 250 | 2 | 1 | 0 | 0 | %66,67 |
| 500 | 3 | 0 | 0 | 0 | %100 |
| 750 | 3 | 0 | 0 | 0 | %100 |

Bu oranlar yalnızca seçilen üç development sorusunun manuel değerlendirmesidir. 272 soruya genellenemez. Parent Coverage bütün kaynakların temsil edilmesini, Evidence Coverage yeterli kanıtın tek chunk içinde korunmasını ölçer. Recall@5 ise retriever'ın ilk beş sonuçta etiketlenen ilgili kaynakları ne ölçüde bulduğunu, Answer Correctness üretilen cevabın doğruluğunu ölçer. Son iki metrik bugün ölçülmedi.

## 10. Otomatik testler, teknik öğrenimler ve sınırlamalar

| Test | Sonuç |
|---|---|
| Chunk ID Test | PASS |
| Chunk Size Test | PASS |
| Empty Chunk Test | PASS |
| Parent Mapping Test | PASS |
| Gold Evidence Mapping Test | PASS |

Toplam 5 test, 5 başarılı, 0 başarısız; başarı oranı %100. Chunk kimlikleri her konfigürasyonda benzersiz, metinler boş değil, parent kimlikleri geçerli ve mapping bütünlüğü korunmuş. Recursive deneylerinde gerçek token sınırları yeniden hesaplanarak kontrol edildi; original baseline token sınırı testinden hariç tutuldu. Bu başarı semantik kanıtın eksiksizliğini veya RAG performansını garanti etmez.

**Üretilen çıktılar:** `data/chunks_original.jsonl` (272), `data/chunks_250.jsonl` (285), `data/chunks_500.jsonl` (273), `data/chunks_750.jsonl` (272); `reports/token_length_analysis.csv`, `reports/chunking_comparison.csv`, `reports/gold_evidence_mapping.csv` (1.102 × 5), `reports/evidence_coverage.csv` (12 × 8), `reports/day_02_test_results.csv`; `figures/token_length_distribution.png` ve `figures/chunking_comparison.png`. Paylaşılan notebook çıktılarında tablolar ve grafikler doğrulandı, bazı kaydetme hücrelerinin başarılı olduğu görüldü; yerel dosyalar bağımsız olarak yeniden okunmadı.

Sınırlamalar: Veri seti önceden parçalanmıştır; tam sözleşme kimliği ve sırası doğrulanmamıştır. Evidence Coverage küçük, seçili bir manuel örneklemle sınırlıdır. Pazartesi incelenen iki final test sorusu bağımsız final ölçümünden hariç tutulacaktır. Embedding, Vector Store, Recall@5 ve cevap üretme performansı henüz ölçülmemiştir.

Bugünün temel teknik kazanımı, kaynak kimliğinin korunması ile cevap için yeterli kanıtın korunmasının farklı olduğunu görmektir. En iyi chunk boyutu yalnızca token istatistikleri veya daha fazla chunk üretilmesiyle belirlenemez. Bir sonraki aşamada aynı değerlendirme koşullarındaki retrieval sonuçları üzerinden karşılaştırma yapılacaktır.
