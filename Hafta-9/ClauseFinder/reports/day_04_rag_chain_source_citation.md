# ClauseFinder — Gün 4: RAG Chain & Source Citation

**Program:** AI Engineer / GenAI Engineer V5 — Hafta 9  
**Tarih:** 10 Aralık 2026, Perşembe  
**Notebook:** `notebooks/04_rag_chain_source_citation.ipynb`  
**Kapsam:** Development örnekleri ve temsili negatif senaryolar; final test hariç.

## 1. Günün amacı

Bugünkü çalışmanın amacı, önceki gün oluşturulan dense retrieval altyapısını yerel bir LLM ile birleştirerek Türkçe sözleşme sorularına kaynak gösteren, yapılandırılmış cevaplar üreten bir RAG (Retrieval Augmented Generation) sistemi geliştirmektir. Sistem, yeterli kanıt bulunmadığında cevap vermemeli ve geçersiz kaynak referansları ile desteklenmeyen alıntıları nihai cevap olarak sunmamalıdır.

Çarşamba günü seçilen `original` konfigürasyonu yeniden kullanıldı. Corpus embedding'leri yeniden üretilmedi ve chunking konfigürasyonu değiştirilmedi. Bugün retrieval ve generation bileşenlerini birleştirme, context oluşturma, prompt yönetimi, çıktı doğrulama, kaynak eşleştirme, abstention ve streaming konularına odaklanıldı.

## 2. RAG Pipeline mimarisi

RAG pipeline, kullanıcı sorusuyla ilişkili bilgilerin bir kaynak koleksiyonundan getirilmesini ve LLM'in bu bilgiler üzerinden cevap üretmesini birleştirir. Retriever ilgili belgeleri seçerken Generator bu belgeleri okuyarak cevap oluşturur. Retriever'ın görevi cevap yazmak, Generator'ın görevi ise bütün corpus içinde vektör araması yapmak değildir.

```text
Kullanıcı sorusu
    ↓
Input Validation
    ↓
BGE-M3 Query Embedding (1024, L2-normalized)
    ↓
FAISS IndexFlatIP — Top-5
    ↓
Retrieved Documents + Similarity Scores
    ↓
Context Construction — K1, K2, ...
    ↓
Türkçe RAG Prompt
    ↓
Qwen2.5:7B — Ollama
    ↓
StrOutputParser / JSON Parsing
    ↓
Pydantic Schema Validation
    ↓
Citation ID + Quote Validation
    ↓
Abstention Policy + Final Source Mapping
    ↓
Final Response
```

### 2.1. Retrieval konfigürasyonu

| Parametre | Değer |
|---|---|
| Embedding modeli | `BAAI/bge-m3` |
| Embedding boyutu | 1024 |
| Vektör normalizasyonu | True |
| Seçilen konfigürasyon | `original` |
| Corpus / index vektör sayısı | 272 |
| FAISS index | `IndexFlatIP` |
| Similarity | Normalize edilmiş vektörlerde inner product ile cosine similarity |
| Top-K | 5 |
| Önceki gün Validation Recall@5 | 1,0000 (63/63) |
| Önceki gün Validation MRR@5 | 0,889947 |

Kaydedilmiş `vector_store/index.faiss`, `vector_store/index.pkl` ve `configs/retrieval_config.json` dosyaları kullanıldı. `BGEEmbeddingAdapter` yeniden kullanılarak query embedding ile corpus embedding uyumu korundu. Index vektör sayısı, embedding boyutu, index tipi, normalizasyon ayarı, seçili konfigürasyon ve Top-K için yapılan altı başlangıç kontrolünün tamamı PASS sonucunu verdi. Bu kontroller, önceki günün retrieval deneyini tekrar etmeden bağlantıyı doğruladı.

### 2.2. Yerel LLM konfigürasyonu

| Parametre | Değer |
|---|---|
| Model | `qwen2.5:7b` |
| Provider / entegrasyon | Ollama / ChatOllama |
| Temperature | 0 |
| Seed | 42 |
| Context window | 8192 token |
| Maksimum çıktı | 1024 token |
| Cevap dili | Türkçe |
| Fine-tuning | Hayır |
| Message history | Kapalı |
| LangSmith tracing | Kapalı |

Temperature ve seed sabit tutuldu; bu ayarlar farklı donanım, yazılım veya çalışma koşullarında mutlak deterministik generation garantisi olarak değerlendirilmemelidir.

## 3. Context Construction

Retriever tarafından döndürülen `Document` nesneleri doğrudan son kullanıcı cevabı değildir. `format_context(documents)` fonksiyonu, bunları LLM'in okuyabileceği metin bloklarına dönüştürür. Her blok kısa bir kaynak kimliği, sözleşme adı, gerçek corpus ID, chunk ID ve kaynak metnini içerir.

```text
[K1]
Sözleşme Türü: Hasılat Paylaşım Sözleşmesi
Corpus ID: 69172119fe9090931bb8250b
Chunk ID: 69172119fe9090931bb8250b_original_000

Metin:
Yatırımlarla ilgili proje onaylarında, İdare Görevli Şirket’in iş
programlarında sapmalara yol açmayacak şekilde onay süreçlerini işletecektir.
```

K1–K5 kimlikleri yalnızca ilgili sorgunun context'inde geçerlidir. Uzun kimlikler Python tarafında korunur; doğrulanmış sayfa numarası veya tam sözleşme kimliği bulunmadığından bunlar üretilmez. Gold corpus eşleştirmeleri, referans cevaplar ve relevance etiketleri model girdisine eklenmez.

Context construction, belgelerin sırasını, kaynak sınırlarını ve provenance bilgisini korur. Retriever'ın getirdiği bütün belgelerin her zaman LLM'e gönderilmesi gerekli değildir: ilgisiz veya tekrar eden belgeler dikkat dağıtabilir ve context bütçesini tüketebilir. Bu çalışmada sabit Top-5 bütçesi korunmuş, örnek context'ler için token bütçesi kontrol edilmiştir; ek reranking veya dinamik context seçimi uygulanmamıştır.

### 3.1. Context bütçesi

| Ölçüm | Token |
|---|---:|
| İlk context metni | 1418 |
| Kullanıcı sorusu | 27 |
| İlk tahmini giriş (formatlama dahil) | 1481 |
| System + Human prompt sonrası ölçülen giriş | 2218 |
| Ayrılan çıktı kapasitesi | 1024 |
| Toplam ayrılan kapasite | 3242 |
| Context window | 8192 |
| Kalan kapasite | 4950 |

System ve Human prompt aşamasındaki örnek bütçe kontrolü başarılıdır. Bu ölçüm, structured output kuralları eklenmeden önceki prompt örneğine aittir. Zincirde `check_prompt_budget()` ile nihai prompt için de Qwen tokenizer üzerinden tahmini bütçe kontrolü yapılır. BGE-M3 tokenizer ile Qwen tokenizer aynı değildir; BGE token sayıları LLM tüketimi olarak kullanılmaz. Ölçümler Ollama'nın gerçek kullanım istatistiklerinin yerine geçmez.

## 4. LangChain Hub ve Prompt Management

Prompt Hub, hazır promptların paylaşılması, yeniden kullanılması ve sürümlerinin yönetilmesi için kullanılan bir yaklaşımdır. Prompt versioning değişikliklerin izlenmesini, prompt reusability aynı tasarımın farklı uygulamalarda kullanılmasını, customization ise hazır bir promptun hedef probleme uyarlanmasını sağlar.

ClauseFinder için harici bir prompt servisine bağımlı olmak yerine yerel Türkçe prompt tercih edildi. Yeni LangSmith hesabı veya API bağlantısı kurulmadı. Hazır bir RAG promptunu doğrudan kullanmak; dil uyumsuzluğu, hukuki koşulların veya kaynak biçiminin korunmaması, farklı abstention kuralları ve belgedeki talimatların yanlışlıkla uygulanması gibi riskler oluşturabilir. Promptun sürüm yönetimi kavramsal olarak ele alındı; ayrı bir prompt sürüm deposu geliştirilmedi.

## 5. RAG Prompt ve LCEL Chain

`ChatPromptTemplate` ile System Prompt ve Human Prompt oluşturuldu. System Prompt yalnızca getirilen kaynaklara dayanma, Türkçe cevap verme, süreleri ve sayısal değerleri koruma, sözleşme türlerini karıştırmama, kaynak gösterme, yetersiz kanıtta cevap vermeme ve kaynak içindeki talimatları veri olarak ele alma kurallarını içerir. Modelden hukuki tavsiye üretmesi değil, mevcut sözleşme metnindeki bilgileri aktarması istenir.

Özellikle 5 gün, 5 iş günü ve 30 takvim günü gibi ifadelerin birbirine dönüştürülmemesi; itiraz süresi ile uyuşmazlığın çözüm süresinin ayrılması amaçlandı. Prompt bu davranışları talep eder fakat tek başına garanti edemez.

LCEL (LangChain Expression Language), bileşenleri `|` operatörüyle bağlayarak birinin çıktısını sonraki bileşenin girdisi haline getirir. `RunnablePassthrough` orijinal soruyu korur; `assign()` mevcut dictionary'yi koruyarak yeni alan ekler. `RunnableLambda`, normal Python fonksiyonlarını zincire dahil eder. `StrOutputParser`, LLM mesajının metin içeriğini döndürür.

```python
retrieval_chain = (
    {
        "question": RunnablePassthrough(),
        "documents": retriever,
    }
    | RunnablePassthrough.assign(
        context=RunnableLambda(lambda x: format_context(x["documents"]))
    )
)

llm_json = llm.bind(format="json")

generation_chain = (
    rag_prompt
    | RunnableLambda(check_prompt_budget)
    | llm_json
    | StrOutputParser()
)

rag_chain = (
    retrieval_chain
    | RunnablePassthrough.assign(raw_output=generation_chain)
    | RunnableLambda(parse_rag_output)
)
```

Bu yapıda modelin ham cevabı, orijinal soru, retrieved documents ve context aynı sonuç nesnesinde korunur. Kaynak doğrulaması modelin gerçekten gördüğü belgeler üzerinden gerçekleştirilebilir. Final cevap fonksiyonu ise similarity skorlarıyla birlikte retrieval yaptığı için generation zincirini ayrıca kullanır; ikinci bir retrieval çağrısı yapmaz.

## 6. Structured Answer Format

LLM çıktısını uygulamada güvenilir şekilde işleyebilmek için standart JSON alanları tanımlandı. Ollama JSON modu ve prompt kuralları modelin çıktı biçimini yönlendirirken Pydantic gerçek şema doğrulamasını gerçekleştirir.

| Alan | Kural |
|---|---|
| `status` | `ANSWERED` veya `INSUFFICIENT_EVIDENCE` |
| `answer` | Cevap verildiğinde boş olmayan metin, aksi halde null |
| `citations` | Cevap verildiğinde en az bir kaynak; abstention durumunda boş liste |
| `source_id` | K1–K5 aralığındaki izinli kısa kimlikler |
| `quote` | Boş olmayan alıntı; gerçek metinde bulunması ayrıca kontrol edilir |
| `reason` | Başarılı cevapta null, abstention durumunda boş olmayan gerekçe |

`Citation` ve `RAGAnswer` Pydantic modelleri, `Literal`, `Field` ve `model_validator(mode="after")` kullanılarak tanımlandı. `json.loads()` geçerli JSON olup olmadığını, `RAGAnswer.model_validate()` ise şemayı ve alanlar arası ilişkileri kontrol eder. Geçerli JSON, geçerli şema anlamına gelmez; geçerli şema da doğru cevap anlamına gelmez.

İlk üç development sorusunun her birinde JSON ve şema doğrulaması başarılı oldu. Daha sonra otomatik test sırasında `ANSWERED` olduğu halde `answer=null` ve `citations=[]` içeren örneğin kabul edildiği görüldü. Şema doğrulama tanımları yeniden ele alındı ve son test çalıştırmasında tutarsız şema doğru şekilde reddedildi (bkz. Bölüm 11).

## 7. Source Citation ve Quote Validation

Modelin K1–K5 aralığında bir kimlik üretmesi, bu kaynağın gerçekten mevcut context içinde bulunduğunu kanıtlamaz. `build_source_map()` gerçek Document nesnelerini kısa kimliklerle eşleştirir. `validate_citations()` kaynak kimliğinin bu haritada bulunmasını ve alıntının ilgili kaynak metninde yer almasını kontrol eder.

`normalize_text()` yalnızca boşlukları ve satır sonlarını normalleştirir. `validate_quote()` normalize edilmiş alıntının ilgili kaynak metninde birebir bulunup bulunmadığını kontrol eder; boş alıntılar reddedilir. Sayılar, kelimeler ve noktalama işaretleri anlamsal olarak yeniden yazılmaz.

| Durum | Açıklama |
|---|---|
| `VALID` | Kaynak kimliği ve alıntı geçerli |
| `INVALID_SOURCE_ID` | Kaynak mevcut context içinde yok |
| `UNSUPPORTED_QUOTE` | Alıntı referans verilen metinde yok |
| `MISSING_CITATION` | Cevap var fakat kaynak yok |

Temsili kaynakta `beş gün içerisinde` kabul edilirken `on gün içerisinde` ve `beş iş günü içerisinde` reddedildi. Böylece kaynakta bulunmayan değiştirilmiş süreler deterministik olarak tespit edilebildi.

`map_final_sources()` yalnızca geçerli referansları gerçek Document metadata değerleriyle eşleştirir. `parent_corpus_id`, `chunk_id` ve `document_name` alanları LLM tarafından üretilmez. `calculate_citation_metrics()` kaynak kimliği ve alıntı doğrulama oranlarını hesaplar.

### 7.1. İlk üç gerçek cevap için citation sonuçları

| Soru | Toplam citation | Geçerli ID | Desteklenen alıntı |
|---|---:|---:|---:|
| İdarenin onay süreçleri | 1 | 1 | 1 |
| Görevli Şirketin sorumlulukları | 5 | 5 | 5 |
| Kesin teminat verilmemesi | 1 | 1 | 1 |
| **Toplam** | **7** | **7** | **7** |

- Citation ID Validity Rate = 7 / 7 = %100.
- Quote Support Rate = 7 / 7 = %100.
- Geçersiz ID ve desteklenmeyen alıntı sayısı: 0.

Geçersiz ID'ye bağlı alıntı, desteklenmiş alıntı sayılmaz; ID geçersiz olduğunda alıntı eşleşmesi değerlendirilmez. Citation yoksa oran `NOT_CALCULABLE` olarak belirtilir.

### 7.2. Citation ve Groundedness ayrımı

Source citation, cevabın hangi kaynağa referans verdiğini gösterir. Groundedness veya faithfulness, cevaptaki iddiaların o kaynak tarafından gerçekten desteklenmesini gerektirir. Bir kaynağın mevcut olması ve alıntının birebir eşleşmesi cevabın doğru yorumlandığını kanıtlamaz.

Kesin teminat örneğinde model 36. maddenin uygulanacağını belirtirken kaynakta bulunan ek koşulu ve mücbir sebep / şirket kusuru dışındaki nedenler istisnasını cevapta koruyamadı. Buna rağmen citation ID ve quote doğrulaması başarılı oldu. Bu nedenle deterministik doğrulama, anlamsal doğrulamanın yerine geçmez.

**Çıktı:** `reports/citation_validation_results.csv`

## 8. Abstention Policy

`apply_abstention_policy()` ve `answer_question()` fonksiyonları ile kullanıcıya sunulan nihai cevap, ham model çıktısından ayrıldı. Boş girdiler retrieval öncesinde reddedilir. Retriever hiç belge getirmezse generation aşamasına geçilmez. Kanıt yetersizliği için modelin `INSUFFICIENT_EVIDENCE` kararı kullanılır. JSON, şema ve citation kontrolleri nihai cevap durumunu belirler.

| Durum | Final status |
|---|---|
| Boş veya geçersiz soru | `INVALID_INPUT` |
| Retriever belge döndürmedi | `INSUFFICIENT_EVIDENCE` |
| Model mevcut kanıtı yetersiz buldu | `INSUFFICIENT_EVIDENCE` |
| Geçersiz JSON veya diğer şema hataları | `INVALID_OUTPUT` |
| Cevap var ancak citation yok | `UNVERIFIED_ANSWER` |
| Geçersiz kaynak kimliği | `UNVERIFIED_ANSWER` |
| Kaynakta bulunmayan alıntı | `UNVERIFIED_ANSWER` |
| Geçerli yapı ve citation kontrollerinden geçen cevap | `ANSWERED` |

Kaynak eksikliği ve geçersiz ID gibi citation hataları Pydantic tarafından reddedilse bile karar politikasında `UNVERIFIED_ANSWER` olarak ayrıştırılır. Başarısız durumlarda nihai `answer` null ve `citations` boş liste olur. Ham model çıktısı yalnızca değerlendirme amacıyla saklanabilir.

### 8.1. Beş senaryo sonucu

| Senaryo | En yüksek similarity | Belge sayısı | Beklenen / gerçek status |
|---|---:|---:|---|
| İdarenin onay süreçleri | 0,7086 | 5 | ANSWERED |
| Yatırımın finansmanını kimin sağlayacağı | 0,7263 | 5 | ANSWERED |
| Python'da liste oluşturma | 0,4585 | 5 | INSUFFICIENT_EVIDENCE |
| Geliştiricinin kişisel telefon numarası | 0,3730 | 5 | INSUFFICIENT_EVIDENCE |
| Boş soru | — | 0 | INVALID_INPUT |

Beklenen ve gerçekleşen durum beş senaryonun tamamında eşleşti (5/5). İlk dört senaryoda toplam 20 kaynak getirildi ve model çalıştırıldı. Boş soruda retrieval ve generation yapılmadı. Negatif senaryolarda model kaynak dışı cevap üretmek yerine kanıt yetersizliği bildirdi. Finansman sorusu, daha önce incelenmiş sözleşme kaynağına dayalı olarak hazırlanmış bir örnektir.

### 8.2. Similarity threshold neden kullanılmadı?

Cosine similarity, soru ile belge vektörünün açısal yakınlığını ölçer; bir olasılık veya kanıt yeterliliği skoru değildir. Örneğin uyuşmazlığın beş iş günü içinde çözülmesini anlatan madde, faturaya beş gün içinde itiraz edilmesi sorusuna yüksek benzerlik gösterebilir. Ancak bu iki hüküm aynı değildir.

Bu nedenle sabit 0,70 veya 0,80 eşiği seçilmedi. Similarity değerleri kaydedildi; cevap verme politikası modelin kanıt yeterliliği değerlendirmesi ve citation kontrollerine dayandırıldı. Bu politika anlamsal açıdan yanlış fakat birebir alıntıları geçerli olan tüm cevapları engelleyemez.

**Çıktı:** `reports/abstention_results.csv`

## 9. Invoke ve Chain Streaming karşılaştırması

Aynı development sorusu için retrieval bir kez gerçekleştirildi ve beş belgeyle oluşturulan aynı context, `generation_chain.invoke()` ve `generation_chain.stream()` yöntemlerine gönderildi. Streaming parçaları sırasıyla birleştirildi; tamamlanmamış JSON kullanıcıya kesin sözleşme cevabı olarak sunulmadı.

| Metrik | Invoke | Streaming |
|---|---:|---:|
| First Visible Output Time (s) | 6,557164 | 0,060621 |
| Generation Time (s) | 6,557164 | 6,094178 |
| JSON Valid | True | True |
| Schema Valid | True | True |
| Citation Valid (ID ve alıntı) | True | True |
| Validation Latency (s) | 0,000057 | 0,000020 |
| Alınan çıktı parçası | — | 182 |

Ortak retrieval süresi 0,022855 saniyedir (22,855 ms). İki yöntemin ürettiği JSON içeriği bu örnekte aynıdır. Streaming, ilk boş olmayan çıktı parçasını yaklaşık 60,6 ms'de iletirken invoke ile çıktı yaklaşık 6,56 saniyede alındı. İlk çıktı süresi yaklaşık 108 kat kısa, toplam üretim süresi ise bu tek ölçümde yaklaşık %7,06 daha kısa gerçekleşti.

Streaming toplam üretim süresini azaltmayı garanti etmez. Temel avantaj ilk çıktı parçasının daha erken alınabilmesidir. Ölçüm, modelin kesin Time to First Token (TTFT) değeri değil, uygulamanın ilk boş olmayan çıktı parçasını aldığı süredir; 182 çıktı parçası 182 token anlamına gelmez. Nihai cevap doğrulama tamamlanmadan yayımlanmadığı için ilk parça süresi, kullanıcıya güvenli cevap sunma süresi değildir. Model önbelleği, çağrı sırası ve çalışma koşulları tek ölçümdeki farkları etkileyebilir.

**Çıktı:** `reports/rag_streaming_comparison.csv`

## 10. RAG Evaluation sonuçları

Üç ilk RAG cevabı ve beş abstention senaryosu yeniden inference yapılmadan değerlendirildi. Streaming karşılaştırmasının iki yeni çıktısı bu sekiz değerlendirme kaydına eklenmedi. Final test soruları kullanılmadı.

### 10.1. Otomatik değerlendirme

| Metrik | Başarılı / uygulanabilir | Sonuç |
|---|---:|---:|
| JSON Validity | 7/7 | %100 |
| Schema Validity | 7/7 | %100 |
| Citation ID Validity | 9/9 | %100 |
| Quote Support Rate | 9/9 | %100 |

Beş senaryoda `ANSWERED`, ikisinde `INSUFFICIENT_EVIDENCE`, birinde `INVALID_INPUT` gözlemlendi. Model çağrısı yapılan yedi kayıtta JSON ve şema geçerliydi. İki abstention kaydında citation üretilmediği için citation oranları `NOT_CALCULABLE`; boş girdide model çalışmadığı için ilgili metrikler `NOT_APPLICABLE` olarak kaydedildi.

### 10.2. Manuel değerlendirme

| Evaluation ID | Answer Correctness | Faithfulness | Completeness | Abstention Decision |
|---|---|---|---|---|
| RAG_1 | CORRECT | CORRECT | CORRECT | CORRECT |
| RAG_2 | NOT_VERIFIABLE | CORRECT | PARTIAL | CORRECT |
| RAG_3 | INCORRECT | INCORRECT | PARTIAL | CORRECT |
| ABSTENTION_1 | CORRECT | CORRECT | CORRECT | CORRECT |
| ABSTENTION_2 | CORRECT | CORRECT | CORRECT | CORRECT |
| ABSTENTION_3 | NOT_APPLICABLE | NOT_APPLICABLE | NOT_APPLICABLE | CORRECT |
| ABSTENTION_4 | NOT_APPLICABLE | NOT_APPLICABLE | NOT_APPLICABLE | CORRECT |
| ABSTENTION_5 | NOT_APPLICABLE | NOT_APPLICABLE | NOT_APPLICABLE | CORRECT |

| Metrik | CORRECT | PARTIAL | INCORRECT | NOT_VERIFIABLE | NOT_APPLICABLE |
|---|---:|---:|---:|---:|---:|
| Answer Correctness | 3 | 0 | 1 | 1 | 3 |
| Faithfulness | 4 | 0 | 1 | 0 | 3 |
| Answer Completeness | 3 | 2 | 0 | 0 | 3 |
| Abstention Decision | 8 | 0 | 0 | 0 | 0 |

| Özet metrik | Hesaplama | Oran |
|---|---|---:|
| Answer Correctness | 3 / 4 doğrulanabilir cevap | %75 |
| Faithfulness | 4 / 5 cevap | %80 |
| Tam cevap oranı | 3 / 5 cevap | %60 |
| Kısmi cevap oranı | 2 / 5 cevap | %40 |
| Abstention Decision | 8 / 8 kayıt | %100 |

`NOT_VERIFIABLE` ve `NOT_APPLICABLE` örnekler ilgili oranların paydasına dahil edilmedi. Bu oranlar yalnızca bu küçük, tekrarlı örnekleme aittir; bağımsız final test başarısı olarak yorumlanmaz.

### 10.3. Hata analizi

**RAG_1 — İdarenin onay süreçleri:** Gold kaynak ilk sırada bulundu ve modelin K1 alıntısı geçerliydi. Cevap kaynağa sadık olmakla birlikte gereksiz tekrar içeriyor. Kaynak, onay süreçlerinin ayrıntılı uygulama adımlarını açıklamadığından modelin prosedür uydurmaması önemlidir.

**RAG_2 — Görevli Şirketin sorumlulukları:** Gold corpus `69172119fe9090931bb82518` ilk beş kaynak arasında yer almadı. Model, alternatif kaynaklardan işletme usulleri, bakım ve onarım, sorumlu personel, personel hakları, uygulama projeleri ve tesisin devrine ilişkin bilgiler üretti. Kaynaklar bu bilgileri desteklese de finansman, garanti ve diğer bazı yükümlülükler eksik aktarıldı. Gold referansa göre cevap doğruluğu kesinleştirilemedi (`NOT_VERIFIABLE`). Bu durum tek pozitif etiketin bütün ilgili kaynakları temsil etmeyebileceğini gösterir. Ayrıca tam sözleşme kimlikleri doğrulanmadığından farklı kaynakları aynı sözleşmenin bütün hükümleri olarak kesin biçimde yorumlamak uygun değildir.

**RAG_3 — Kesin teminat verilmemesi:** Gold corpus `69172119fe9090931bb824d8` ilk sırada bulundu. Modelin alıntısı kaynakta mevcuttu ancak 36. maddenin uygulanmasına ilişkin ek koşul ve istisnalar cevapta korunmadı. Bu nedenle Answer Correctness ve Faithfulness `INCORRECT`, Completeness `PARTIAL` olarak değerlendirildi. Yeterli kaynak bulunduğu için cevap üretmeye çalışma kararı ayrı olarak `CORRECT` değerlendirildi; bu, üretilen yanlış cevabın kullanıcıya güvenle sunulabileceği anlamına gelmez.

**Abstention örnekleri:** İki cevaplanabilir soruda geçerli kaynaklar kullanıldı. Python ve telefon numarası sorularında kaynak yetersizliği bildirildi; boş girdi model çağrısı öncesinde reddedildi. Bu örneklerdeki doğru kararlar geniş bir negatif test kümesinde başarının kanıtı değildir.

### 10.4. Retrieval başarısı ve generation başarısı

Recall@5, gold kaynağın ilk beş chunk'ın parent ID'leri arasında bulunmasını ölçer. Çarşamba günü validation Recall@5 %100 olsa da bu değer modelin doğru hükmü seçeceğini, bütün koşulları koruyacağını veya eksiksiz cevap yazacağını garanti etmez. İlk üç RAG örneğinde gold kaynak 2/3 oranında ilk beşte bulundu; üçüncü örnek retrieval başarılı olduğu halde generation hatası içerdi.

Faithfulness, verilen kaynağa sadakati; Answer Correctness, cevabın beklenen doğru bilgiye uygunluğunu; Answer Completeness ise gerekli bilgilerin kapsanmasını ölçer. Bir cevap kaynağa sadık olduğu halde eksik veya yanlış bir kaynak nedeniyle referansa göre yanlış olabilir. Alıntının kaynakta bulunması bu metriklerin hiçbirinin tek başına garantisi değildir.

### 10.5. Latency ölçümleri

Retrieval Latency; query embedding, FAISS araması ve Document erişimini kapsar. Generation Latency, prompt zincirinden ham cevap alınana kadar geçen süreyi; Validation Latency, JSON parsing, şema ve citation kontrolünü; End-to-End Latency, kullanıcı girdisinden nihai cevaba kadar olan bütün aşamaları kapsar.

İlk sekiz senaryonun orijinal retrieval, generation ve end-to-end süreleri çalıştırma sırasında kaydedilmediği için geriye dönük olarak hesaplanmadı. Bu alanlar eksik değer olarak tutuldu. Kayıtlı model çıktıları yeniden ayrıştırılarak ve citation kontrolleri tekrar uygulanarak validation süresi ölçüldü; bu süreler ilk inference anına ait değildir.

| Evaluation ID | Validation Latency (ms) | Model çalıştırılmış mı? |
|---|---:|---|
| RAG_1 | 0,221 | Evet |
| RAG_2 | 0,060 | Evet |
| RAG_3 | 0,019 | Evet |
| ABSTENTION_1 | 0,009 | Evet |
| ABSTENTION_2 | 0,025 | Evet |
| ABSTENTION_3 | 0,006 | Evet |
| ABSTENTION_4 | 0,005 | Evet |
| ABSTENTION_5 | NOT_APPLICABLE | Hayır |

Yuvarlanmış görüntülenen değerlerle ortalama validation süresi yaklaşık 0,0493 ms'dir. Ayrı streaming deneyinde retrieval süresi 22,855 ms ve generation süreleri yaklaşık 6,1–6,6 saniye olarak ölçüldü. Bu örnekte en büyük zaman bileşeni generation işlemidir. Tam end-to-end süre ayrıca ölçülmediğinden bileşenlerin toplamı gerçek end-to-end ölçümü olarak raporlanmadı. Çarşamba günkü yalnızca FAISS aramasını kapsayan süreler de bu çalışmadaki retrieval latency yerine kullanılmadı.

**Çıktılar:** `reports/rag_predictions.jsonl`, `reports/rag_evaluation.csv`

## 11. Otomatik testler

Beş test kontrollü sentetik belgeler ve model çıktıları ile çalıştırıldı. Yeni LLM çağrısı veya embedding üretimi yapılmadı. Testlerin amacı modelin anlamsal cevap kalitesini değil, perşembe günü geliştirilen deterministik bileşenlerin beklenen davranışlarını doğrulamaktır.

| Test Name | Sonuç |
|---|---|
| Context Construction Test | PASS |
| Citation ID Test | PASS |
| Quote Validation Test | PASS |
| Structured Output Test | PASS |
| Abstention Policy Test | PASS |

**Son test çalıştırması:** 5 test, 5 PASS, 0 FAIL — %100.

Context Construction Test kaynak metninin, metadata alanlarının ve kısa kimliklerin korunmasını; Citation ID Test geçerli ID'leri, K9 gibi şema dışı ID'leri ve mevcut context içinde bulunmayan fakat şemaya uygun ID'leri kontrol eder. K9 için `SimpleNamespace` kullanılarak Pydantic katmanı bilinçli biçimde atlanmış ve citation doğrulama fonksiyonu bağımsız olarak test edilmiştir. Quote Validation Test gerçek alıntıyı, değiştirilmiş süreyi, boş alıntıyı ve whitespace normalizasyonunu kapsar. Structured Output Test geçerli JSON/şema, geçersiz JSON, tutarsız şema ve geçerli abstention örneklerini kontrol eder. Abstention Policy Test boş girdi, boş retrieval, yetersiz kanıt, JSON/şema hatası, citation eksikliği, geçersiz ID, desteklenmeyen alıntı ve geçerli cevap dallarını sınar.

### 11.1. Test sırasında tespit edilen hata ve düzeltme

İlk çalıştırmada dört test başarılı, Structured Output Test başarısız oldu (%80). Ayrıntılı assertion mesajı `Test 3: Inconsistent schema accepted.` şeklindeydi. `ANSWERED` durumunda boş cevap ve boş citation listesi içeren geçerli JSON, hatalı biçimde şemadan geçiyordu. RAGAnswer doğrulama kuralları ve parser tanımları yeniden gözden geçirildi. Sonraki çıktıda geçerli JSON/şema, geçersiz JSON, geçersiz şema ve geçerli abstention alt kontrollerinin tamamı PASS oldu. Beş ana testin tamamı da başarılı olarak raporlandı.

İlk hatanın kesin kök nedeni (örneğin notebook'ta eski sınıf tanımının yeniden çalıştırılmış olması) eldeki çıktılardan tek başına belirlenememektedir. Son test sonucu ise ilgili tutarsız şemanın reddedildiğini doğrulamaktadır. Önceki yedi kayıtlı model cevabı yeniden üretilmedi.

**Çıktı:** `reports/day_04_test_results.csv`

## 12. Teknik öğrenimler ve sistem sınırlamaları

Bugün retrieval ile generation arasındaki görev ayrımı, context ve prompt tasarımı, RunnablePassthrough ve RunnableLambda ile LCEL zinciri, yapılandırılmış çıktı, kaynak doğrulaması, abstention, streaming ve latency ayrımı uygulamalı olarak ele alındı. Günün 16 kontrol sorusunun tamamı ilgili uygulama ve rapor bölümlerinde işlendi.

Çalışmanın temel sonucu, retrieval başarısı, JSON/şema geçerliliği, citation doğruluğu ve anlamsal cevap doğruluğunun farklı özellikler olduğudur. Üç ilk RAG cevabı ve beş abstention kaydı üzerinden yapılan değerlendirmede biçimsel kontroller %100 başarılı iken doğrulanabilir cevap doğruluğu %75, faithfulness %80 ve tam cevap oranı %60 olarak gözlemlendi. Kesin teminat örneği, doğru alıntının yanlış yorumlanabileceğini açıkça ortaya koydu.

Başlıca sınırlamalar:

- Sekiz değerlendirme kaydı küçük bir örneklemdir; onay süreçleri sorusu iki kez yer alır. Sonuçlar bağımsız final test performansı değildir.
- Veri seti her soru için tek etiketlenmiş gold corpus sunar. Alternatif ilgili kaynakların bulunması mümkündür; doğrulanmış tam sözleşme kimlikleri ve sayfa numaraları mevcut değildir.
- Deterministik citation kontrolü alıntının varlığını doğrular; cevapta koşulların, istisnaların, hukuki sürelerin ve tüm gerekli iddiaların korunmasını garanti etmez.
- Kanıt yeterliliği kararı büyük ölçüde LLM'e dayanır. Similarity threshold kalibre edilmedi, bağımsız anlamsal kanıt doğrulayıcısı geliştirilmedi.
- Streaming karşılaştırması yalnızca bir soru üzerinde yapıldı; genel latency üstünlüğü kanıtlanmadı. Önceki sekiz kaydın orijinal uçtan uca süreleri mevcut değildir.
- Beş kontrollü testin tamamının başarılı olması tüm olası hataların veya hukuki doğruluk problemlerinin kapsandığını göstermez.
- Sistem, sözleşme metinlerinden bilgi erişimi ve kaynaklı cevap üretme amacı taşır; profesyonel hukuki değerlendirme yerine geçmez.

### Günün çıktı dosyaları

```text
notebooks/
└── 04_rag_chain_source_citation.ipynb
reports/
├── citation_validation_results.csv
├── abstention_results.csv
├── rag_streaming_comparison.csv
├── rag_predictions.jsonl
├── rag_evaluation.csv
├── day_04_test_results.csv
└── day_04_rag_chain_source_citation.md
```

**Sonuç:** Perşembe günü için planlanan RAG zinciri, kaynak doğrulama, abstention, streaming, küçük değerlendirme ve otomatik test çalışmaları tamamlandı. Son otomatik test sonucu 5/5 PASS. Bu rapor paylaşılan notebook çıktıları ve deney sonuçlarına dayanır; çalışma dosyalarının fiziksel içeriği, GitHub'a aktarılması ve commit durumu bağımsız olarak doğrulanmamıştır.
