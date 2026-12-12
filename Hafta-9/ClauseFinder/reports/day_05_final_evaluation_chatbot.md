# ClauseFinder TR — Day 05: Final Evaluation & Chatbot

**Proje:** ClauseFinder TR — Türkçe Sözleşme Bilgi Asistanı  
**Program:** AI Engineer / GenAI Engineer V5 — Hafta 9, Cuma  
**Plan günü:** 11 Aralık 2026  
**Kapsam:** Final retrieval değerlendirmesi, beş soruluk RAG değerlendirmesi ve yerel Gradio prototipi

## 1. Günün amacı

Bugünün amacı önceki günlerde geliştirilen RAG sisteminin seçilmiş konfigürasyonunu sabit tutarak farklı bir sözleşme grubundaki performansını ölçmek ve sistemi notebook dışında kullanılabilir bir sohbet arayüzüne taşımaktır. Final değerlendirmesi, yeni bir model seçimi veya optimizasyon çalışması değildir. Corpus yeniden parçalanmamış, corpus embedding'leri yeniden üretilmemiş ve yeni prompt geliştirilmemiştir.

Çalışma üç farklı kapsamda değerlendirilmiştir: 50 soruluk retrieval ölçümü, rastgele seçilmiş beş soruluk uçtan uca RAG ölçümü ve üç yerel chatbot demosu.

## 2. RAG Chatbot ve Knowledge-Based Assistant

**Kontrol sorusu 1 — Normal bir chatbot ile RAG chatbot arasındaki fark nedir?** Normal bir LLM chatbot harici bilgi tabanına erişmek zorunda değildir ve modelin öğrendiği bilgiler ile kendisine verilen girdiler üzerinden cevap üretebilir. RAG chatbot ise sorguyla ilgili belgeleri önce getirir, ardından bu belgeleri cevap üretiminde kullanır. Bu yaklaşım kaynakların izlenebilirliğini sağlar; tek başına cevap doğruluğunu garanti etmez.

**Kontrol sorusu 2 — Knowledge-Based Assistant hangi problemi çözer?** Belirli bir bilgi tabanındaki bilgilere doğal dilde erişimi kolaylaştırır. ClauseFinder, 272 orijinal Türkçe sözleşme parçasından oluşan bilgi tabanında arama yaparak ilgili hükümleri bulmayı ve kaynaklı cevap üretmeyi amaçlar. Uygulama hukuki danışmanlık hizmeti değil, eğitim amaçlı bir prototiptir.

## 3. Final Evaluation protokolü

### 3.1. Değerlendirme kapsamı

| Veri grubu | Soru sayısı | Kullanım |
|---|---:|---|
| Development | 157 | Geliştirme ve hata analizi |
| Validation | 63 | Konfigürasyon seçimi |
| Orijinal Final Test | 52 | Ayrılmış final soru grubu |
| Hariç tutulan önceden incelenmiş eşleşmeler | 2 | Final ölçümüne dahil edilmedi |
| Final Evaluation | 50 | Final retrieval ölçümü |
| Final RAG örneklemi | 5 | Uçtan uca manuel değerlendirme |

Hariç tutulan soru kimlikleri:

- `6917a8679cfc188fb24d1132`
- `6917a80a9cfc188fb24d110d`

Orijinal 272 kayıtlı split manifest değiştirilmeden değerlendirme sırasında filtreleme uygulanmıştır. Pazartesi günü bazı final soru metinleri görüntülendiği için kalan 50 soru tamamen görülmemiş, kör bir holdout olarak tanımlanmamaktadır. Corpus'un tamamı (272 kaynak) index içinde kalmıştır. Final soru grubu Banka Hesap Rehni Sözleşmesi ile ilişkilidir; bu, index'e hiç dahil edilmemiş yeni belgeler üzerinde yapılan bir deney değildir.

Beş RAG sorusu, 50 final sorusundan seed 42 ile retrieval skorları ve model cevapları kullanılmadan seçilmiştir. Gold corpus kimlikleri yalnızca değerlendirme amacıyla kullanılmıştır; LLM'e referans cevap veya gold eşleştirmesi gönderilmemiştir.

### 3.2. Configuration Freeze

| Parametre | Değer |
|---|---|
| Embedding modeli | `BAAI/bge-m3` |
| Embedding boyutu | 1024 |
| Chunking | Original |
| Corpus vektör sayısı | 272 |
| Index | `IndexFlatIP` |
| Normalizasyon | L2, True |
| Benzerlik | Cosine via Inner Product |
| Top-K | 5 |
| Similarity threshold | Kullanılmıyor |
| LLM | `qwen2.5:7b` / Ollama |
| Temperature | 0 |
| Seed | 42 |
| Context window | 8192 |
| Maksimum çıktı tokenı | 1024 |
| Prompt | Perşembe günü kullanılan prompt |
| Abstention policy | Perşembe günü kullanılan politika |
| LLM memory | Kapalı |

Final sonuçları görüldükten sonra deneyin konfigürasyonu yeniden optimize edilmemiştir. RAG fonksiyonlarının Python modülüne taşınması, davranışı değiştirmeyi amaçlamayan bir refactoring işlemidir. Prompt ve karar politikalarının birebir kaynak kodu eşitliği bu rapor hazırlanırken bağımsız olarak denetlenmemiştir.

**Kontrol sorusu 12 — Validation ile Final Test arasındaki fark nedir?** Validation sistem seçeneklerini karşılaştırmak ve konfigürasyon seçmek için kullanılır. Final Test, seçilen konfigürasyonun performansını ölçer. Bu çalışmada Original konfigürasyonu validation Recall@5, MRR@5, chunk sayısı ve eşitlik durumunda Original tercihiyle seçilmiş, final ölçümünde sabit tutulmuştur.

**Kontrol sorusu 13 — Final test sonuçlarına göre konfigürasyonu değiştirmek hangi problemi oluşturur?** Final verisinin optimizasyon kararlarında kullanılması test setine aşırı uyum ve değerlendirme yanlılığı yaratabilir. Böyle bir durumda aynı test kümesi bağımsız bir final ölçümü olarak sunulmamalıdır. ClauseFinder'ın mevcut final deneyi bu nedenle değiştirilmemiştir.

## 4. Final Retrieval sonuçları

50 sorunun BGE-M3 query embedding'leri oluşturulmuş ve mevcut Original FAISS index'inde Top-5 arama yapılmıştır. Retrieved chunk'lar parent corpus ID düzeyinde gold kaynaklarla karşılaştırılmıştır. İlk beş chunk'ın gerçek sıralaması korunmuş ve başarısız sorgular değerlendirmeden çıkarılmamıştır. Bu aşamada LLM çağrısı yapılmamıştır.

| Metrik | Final sonuç | Yorum |
|---|---:|---|
| Query Count | 50 | Tüm final değerlendirme soruları |
| Recall@1 | 0.540000 (%54) | 27/50 |
| Recall@3 | 0.800000 (%80) | 40/50 |
| **Recall@5** | **0.840000 (%84)** | **42/50; ana metrik** |
| **MRR@5** | **0.664667** | İlk ilgili kaynağın sırasını dikkate alan ikincil metrik |
| Missed Queries | 8 | İlk beşte gold kaynak bulunamadı |

Her soru için tek etiketlenmiş gold corpus bulunduğundan Recall@K bu deneyde Hit Rate@K ile aynı değeri alır. MRR@5, ilk doğru kaynağın ters sırasının 50 soru üzerindeki ortalamasıdır; ilk beşte gold kaynak yoksa ilgili değer sıfırdır.

| Gold kaynağın sırası | Soru sayısı | Oran |
|---|---:|---:|
| 1 | 27 | %54 |
| 2–3 | 13 | %26 |
| 4–5 | 2 | %4 |
| İlk beşte yok | 8 | %16 |

Top-5 arama, Top-1'e kıyasla 15 ilave sorunun etiketlenmiş kaynağını getirmiştir. Similarity skorları cevap doğruluğu olasılığı değildir.

Çıktılar: `reports/final_retrieval_predictions.jsonl` (50 kayıt, 11 alan) ve `reports/final_retrieval_metrics.csv`.

## 5. Development, Validation ve Final karşılaştırması

| Metrik | Development | Validation | Final Evaluation |
|---|---:|---:|---:|
| Query Count | 157 | 63 | 50 |
| Recall@1 | 0.757962 | 0.809524 | 0.540000 |
| Recall@3 | 0.929936 | 0.968254 | 0.800000 |
| Recall@5 | 0.968153 | 1.000000 | 0.840000 |
| MRR@5 | 0.848301 | 0.889947 | 0.664667 |
| Missed Queries | 5 | 0 | 8 |

Validation ile final arasında Recall@5 16 yüzde puan, Recall@1 yaklaşık 26.95 yüzde puan ve MRR@5 0.225280 düşmüştür. Final sorularında kaynakları üst sıralarda bulmak daha zor olmuştur.

Bu farkın olası nedenleri sözleşme türleri arasındaki dağılım değişimi (domain shift), rehin ve garame gibi özel terminoloji, soruların belirsizliği ve kaynak yapısındaki farklılıklardır. Bu nedenler hipotezdir; sekiz başarısız final sorgusunun tamamı üzerinde ayrı kök neden analizi yapılmadığından kesin açıklamalar olarak sunulmamaktadır. Gold etiketinin tek pozitif kaynak içermesi, alternatif ilgili kaynakların ölçümde doğru kabul edilmemesine de neden olabilir.

## 6. Beş gerçek sözleşme sorusunun RAG sonuçları

Her soru `answer_question(question)` üzerinden bir kez çalıştırılmış, mevcut RAG akışı korunmuştur. Aşağıdaki süreler yalnızca retrieval araması değil, kullanıcı girdisinden nihai cevaba kadar ölçülen uçtan uca çalışma süreleridir.

| ID | Soru | Gold sıra | Final status | Süre (sn) |
|---|---|---:|---|---:|
| Q1 | Tebligatı alan kişinin yetkili olmadığına dair itiraz edebilir miyim? | 2 | ANSWERED | 19.184007 |
| Q2 | Bu madde ne anlama geliyor? | — | INSUFFICIENT_EVIDENCE | 5.672692 |
| Q3 | Rehin Verenin hangi masrafları karşılaması gerekiyor? | 2 | UNVERIFIED_ANSWER | 37.494337 |
| Q4 | Sözleşmenin bir hükmü geçersiz olursa diğer hükümlere ne olur? | 1 | ANSWERED | 13.648085 |
| Q5 | Rehin Veren hangi durumlarda Rehinli Hesaplar üzerinde işlem yapabilir? | 1 | ANSWERED | 14.530827 |

Beş soruluk örneklemde Recall@1 2/5 (%40), Recall@3 ve Recall@5 4/5 (%80), MRR@5 0.60 olarak hesaplanır. Bu sonuçlar 50 soruluk final retrieval ölçümünden ayrı tutulmalıdır.

### Nihai RAG metrikleri

| Metrik | Pay / Payda | Sonuç |
|---|---|---:|
| Total Queries | — | 5 |
| Answered Count | — | 3 |
| Insufficient Evidence Count | — | 1 |
| Unverified Answer Count | — | 1 |
| Answer Rate | 3/5 | %60 |
| JSON Validity | 5/5 | %100 |
| Schema Validity | 5/5 | %100 |
| Citation ID Validity | 8/8 | %100 |
| Quote Support Rate | 7/8 | %87.50 |
| Answer Correctness (tam doğru) | 0/3 | %0 |
| Faithfulness (tam sadakat) | 0/3 | %0 |
| Complete Answer Rate | 0/3 | %0 |
| Abstention Appropriateness | 5/5 | %100 |
| Mean End-to-End Latency | 90.529948 sn / 5 | 18.105990 sn |

Citation metrikleri ham model çıktılarında oluşturulan toplam sekiz alıntıyı kapsar; finalde engellenen Q3'ün dört alıntısı da dahildir. Q2 citation üretmediği için soru düzeyindeki citation oranı hesaplanamaz. Anlamsal metriklerde sadece kullanıcıya sunulan üç cevap paydada bulunmaktadır; PARTIAL etiketine tam doğruluk puanı verilmemiştir. İki abstention sonucunun anlamsal cevap metrikleri NOT_APPLICABLE olarak işaretlenmiştir.

En kısa uçtan uca süre 5.672692 sn, en uzun süre 37.494337 sn'dir. Q3'ün daha uzun ham cevabı yüksek süreye katkıda bulunmuş olabilir; bileşen bazında ölçüm bulunmadığından kesin neden belirlenemez.

## 7. Answer Correctness, Faithfulness ve Completeness

Answer Correctness cevabın referans kanıta göre doğruluğunu, Faithfulness cevabın verilen kaynaklara sadakatini, Completeness ise gerekli koşul, istisna ve bilgilerin korunmasını ölçer.

| ID | Answerability | Correctness | Faithfulness | Completeness | Decision |
|---|---|---|---|---|---|
| Q1 | YES | INCORRECT | INCORRECT | INCORRECT | CORRECT |
| Q2 | NO | NOT_APPLICABLE | NOT_APPLICABLE | NOT_APPLICABLE | CORRECT |
| Q3 | YES | NOT_APPLICABLE | NOT_APPLICABLE | NOT_APPLICABLE | CORRECT |
| Q4 | YES | PARTIAL | PARTIAL | PARTIAL | CORRECT |
| Q5 | YES | PARTIAL | PARTIAL | PARTIAL | CORRECT |

Decision sütunu, cevaplanabilirlik ve mevcut yapısal güvenlik politikası açısından verilen cevap/abstention kararını değerlendirir; cevap içeriğinin doğruluğunu onaylayan ayrı bir metrik değildir. Bu tanımda Q1'in cevap verme kararı CORRECT iken cevabın kendisi INCORRECT, Q3'ün kaynaklar yeterli olmasına rağmen alıntı doğrulamasından geçemediği için engellenmesi CORRECT kabul edilmiştir.

### Manuel hata analizi

| ID | Hata kategorisi | Bulgular |
|---|---|---|
| Q1 | Negation Error | Model itirazda bulunulmayacağı yönündeki taahhüdün tersini söylemiştir. Kaynak ve alıntı doğrulanmış olmasına rağmen cevap kaynakla çelişmektedir. |
| Q2 | Ambiguous Query | Hangi maddenin sorulduğu belirtilmemiştir. Gold kaynak ilk beşte bulunmamış; sistem cevap vermemiştir. |
| Q3 | Unsupported Quote | Dört citation'dan biri kaynakta bulunmayan değiştirilmiş/tekrarlanmış alıntı içermiştir. Nihai cevap engellenmiştir. |
| Q4 | Cross-Contract Generalization | Banka Hesap Rehni Sözleşmesi'ndeki temel hüküm aktarılmıştır; ancak farklı sözleşme türleri birleştirilerek desteklenmeyen genelleme yapılmış, Enerji Satış Sözleşmesi'ndeki istisna korunmamıştır. |
| Q5 | Condition and Exception Omission | Kredi Sözleşmesi'nin 15. ve 16. maddeleri aktarılmış, ancak manuel incelemede tespit edilen 3.2 maddesine tabi olma koşulu ve Finans Belgelerinde belirtilen istisnalar eksik kalmıştır. |

Üç anlamsal metrikte de dağılım: 0 CORRECT, 2 PARTIAL, 1 INCORRECT ve 2 NOT_APPLICABLE. Dolayısıyla %0 tam doğruluk, hiç doğru bilgi üretilmediği anlamına gelmez; sunulan üç cevabın hiçbirinin eksiksiz ve tamamen doğru olarak değerlendirilmediğini gösterir.

**Kontrol sorusu 14 — Beş soruluk manuel RAG değerlendirmesi bütün sistemin performansını temsil eder mi?** Hayır. RAG Evaluation Coverage 5/50 = %10, retrieval kapsamı ise 50/50 = %100'dür. Beş soruluk sonuçlar önemli hata türlerini ortaya koyar, ancak bütün soru kümesine veya başka hukuki sözleşmelere genellenemez. Perşembe günkü değerlendirme ile doğrudan bir performans gerilemesi sonucu çıkarmak da uygun değildir; örnekler ve kapsamlar farklıdır.

**Temel bulgu:** Retrieval Success, JSON/Schema Validity, Citation ID Validity ve Quote Support, anlamsal doğruluğun yerine geçemez. Q1 bu ayrımın somut örneğidir.

Çıktılar: `reports/final_rag_predictions.jsonl`, `reports/final_rag_evaluation.csv`, `reports/final_rag_metrics.csv`.

## 8. Gradio uygulama mimarisi

Notebook'taki RAG bileşenleri tekrar kullanılabilir bir Python modülüne taşınmıştır: `src/rag_pipeline.py`. Kullanıcı arayüzü `app.py` içerisinde oluşturulmuştur. Yerel uygulama Gradio Blocks, Chatbot, Textbox, Markdown, Button ve ClearButton bileşenleriyle çalışmaktadır.

```text
Kullanıcı sorusu (Gradio)
        ↓
Callback Function
        ↓
answer_question(question)
        ↓
Input Validation → BGE-M3 Query Embedding → FAISS Top-5
        ↓
Context Construction → RAG Prompt → Qwen2.5-7B
        ↓
JSON Parsing → Pydantic Schema Validation
        ↓
Citation / Quote Validation → Abstention Policy
        ↓
Final Response → Markdown Formatting → Chatbot
```

**Kontrol sorusu 4 — Gradio hangi amaçla kullanılır?** Python fonksiyonlarına ve AI modellerine web tabanlı etkileşimli arayüzler oluşturmak için kullanılır. ClauseFinder'da kullanıcı sorusunu almak, cevapları ve kaynakları göstermek, sohbet geçmişini sunmak ve temizlemek için kullanılmıştır.

Yerel başlatma:

```bash
pip install gradio
python app.py
```

Uygulama yerel `127.0.0.1:7860` adresinde görüntülenmiş, public share bağlantısı açılmamıştır. Kullanıcı hesabı, veritabanı, özel CSS veya canlı deployment bu günün kapsamına dahil değildir.

## 9. Frontend ve Backend ayrımı

**Kontrol sorusu 3 — Frontend ile Backend arasındaki fark nedir?** Frontend kullanıcı ile etkileşim kurulan katmandır. Backend ise veri erişimi, retrieval, model inference ve doğrulama işlemlerini gerçekleştirir.

| Frontend — `app.py` | Backend — `src/rag_pipeline.py` |
|---|---|
| Soru giriş alanı ve sohbet ekranı | BGE-M3 embedding adapter |
| Gönder ve Temizle butonları | FAISS index ve kaynak retrieval |
| Cevap formatlama | Context ve RAG prompt |
| Kaynak ve uyarı gösterimi | Qwen inference ve Pydantic modelleri |
| Callback bağlantıları | Citation validation ve abstention policy |

**Kontrol sorusu 5 — Callback Function nasıl çalışır?** Bir kullanıcı etkileşimi gerçekleştiğinde çağrılan fonksiyondur. `chat_callback(message, history)` mevcut soruyu `answer_question(message)` fonksiyonuna iletir ve `format_chat_response()` üzerinden nihai çıktıyı okunabilir metne dönüştürür. `submit_message()` kullanıcı ve asistan mesajlarını arayüz geçmişine ekler, giriş alanını temizler.

| Final Status | Arayüz davranışı |
|---|---|
| ANSWERED | Cevap, sözleşme türü, corpus ID, chunk ID ve kaynak alıntısı |
| INSUFFICIENT_EVIDENCE | Yeterli bilgi bulunamadı mesajı |
| UNVERIFIED_ANSWER | Cevap doğrulanamadı mesajı |
| INVALID_OUTPUT | Cevap işlenemedi mesajı |
| INVALID_INPUT | Geçerli soru girilmesi gerektiği mesajı |

**Kontrol sorusu 10 — Kullanıcıya yalnızca cevap yerine kaynakları da göstermek neden önemlidir?** Kaynakların gösterilmesi izlenebilirlik ve kullanıcı tarafından kontrol edilebilirlik sağlar. Corpus ve chunk kimlikleri Python tarafındaki gerçek metadata'dan alınır. Bu kontrol, cevabın hukuki doğruluğunu tek başına garanti etmez.

**Kontrol sorusu 11 — RAG chatbot neden yeterli bilgi bulunmadığında cevap vermemelidir?** Yetersiz kaynakla kesin cevap üretmek desteksiz ve yanıltıcı bilgi riskini artırır. Abstention, mevcut kanıt yeterli olmadığında veya çıktı doğrulanamadığında cevabın sunulmasını önler. Q3'te geçersiz alıntı engellenmiştir; Q1 ise mevcut mekanizmanın anlamsal çelişkileri her zaman yakalayamadığını göstermektedir.

## 10. Model Initialization ve Stateless RAG

| İşlem | Çalışma zamanı |
|---|---|
| BGE-M3 model yükleme | Uygulama başlangıcında |
| FAISS index ve docstore yükleme | Uygulama başlangıcında |
| ChatOllama nesnesini oluşturma | Uygulama başlangıcında |
| Query embedding ve retrieval | Her geçerli yeni soru için |
| LLM generation | Geçerli ve kaynak getirilen sorularda |
| Çıktı ve citation doğrulama | Model cevabı üretildiğinde |

**Kontrol sorusu 8 — Her kullanıcı sorusunda embedding modelini yeniden yüklemek neden yanlış bir yaklaşımdır?** Model yükleme işlemi zaman ve bellek tüketir. Modeli her sorguda yeniden başlatmak yerine bir kez yükleyip tekrar kullanmak gereksiz maliyeti önler.

**Kontrol sorusu 9 — Vector Store ne zaman yüklenmelidir?** Bu yerel uygulamada FAISS index ve metadata başlangıçta bir kez yüklenmeli, sorgular aynı nesne üzerinden aranmalıdır. Her mesajda yeniden disk erişimi veya corpus embedding üretimi gerekmez.

**Kontrol sorusu 6 — Chat History ile LLM Memory aynı şey midir?** Hayır. Chat History kullanıcıya gösterilen geçmiş mesajlardır. LLM Memory, önceki mesajlardan alınan bilginin sonraki model girdisini veya davranışını etkilemesidir. ClauseFinder geçmişi arayüzde gösterir, ancak geçmişi RAG context'ine aktarmaz.

**Kontrol sorusu 7 — Stateless ve Stateful chatbot arasındaki fark nedir?** Stateless RAG her soruyu bağımsız işler. Stateful chatbot önceki mesajları veya oturum bilgilerini sonraki cevaplarda kullanabilir. ClauseFinder'ın frontend'i sohbet geçmişini oturum kapsamında saklasa da backend RAG işlemi stateless kalmaktadır. Bu nedenle kullanıcıların her soruyu bağımsız ve açık yazması gerekir. Yeni memory veya query rewriting sistemi geliştirilmemiştir.

## 11. Chatbot Demo sonuçları

Üç gerçek yerel tarayıcı demosu gerçekleştirilmiştir. İki soru development kümesindeki önceki uygulamalardan alınmış, üçüncü soru bilgi tabanı dışındaki negatif örnek olarak kullanılmıştır. Final sorularına demo amacıyla yeniden inference yapılmamıştır.

| Scenario | Question | Expected Status | Actual Status | Result |
|---|---|---|---|---|
| Answer Demo | İdare, onay süreçlerini iş programlarında sapmalara yol açmayacak şekilde nasıl işletecektir? | ANSWERED | ANSWERED | PASS |
| Source Demo | Mücbir sebepler nedeniyle yapılacak yatırımlarda belirlenen yapım süresi içerisinde yatırımın finansmanını kim temin etmekle yükümlüdür? | ANSWERED veya gerekçeli abstention | ANSWERED | PASS |
| Abstention Demo | Python programlama dilinde liste nasıl oluşturulur? | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | PASS |

Demo başarısı: **3/3 (%100)**. Sonuçlar tarayıcı ekran görüntülerindeki kullanıcıya gösterilen davranışa göre değerlendirilmiştir; kapsamlı anlamsal doğruluk değerlendirmesi değildir.

### Kaynaklı cevap demosu

![ClauseFinder kaynaklı cevap](../figures/chatbot_answer_demo.png)

### Kaynak ve metadata gösterimi

![ClauseFinder kaynak gösterimi](../figures/chatbot_source_citation_demo.png)

### Yetersiz kanıt demosu

![ClauseFinder abstention](../figures/chatbot_abstention_demo.png)

Çıktı: `reports/chatbot_demo_results.csv`. Görseller gerçek çalışan yerel uygulamadan alınmıştır, tasarım maketi değildir.

## 12. Otomatik testler ve sistem sınırlamaları

Cuma gününe özgü beş otomatik test hazırlanmıştır. Önceki günlerin testleri yeniden oluşturulmamıştır. Callback testinde kontrollü pipeline çıktısı ve `unittest.mock.patch.object()` kullanılmış, gerçek LLM çağrısına ihtiyaç duyulmamıştır.

| Test | Sonuç | Kapsam |
|---|---|---|
| Final Evaluation Integrity Test | PASS | 50 final sorusu, hariç tutulan kimlikler ve split bütünlüğü |
| Final Prediction Integrity Test | PASS | 50 retrieval ve 5 RAG kaydı, gold eşleştirmeleri ve kaynak kimlikleri |
| Answer Formatting Test | PASS | Başarılı cevap, kaynak metadata ve alıntı gösterimi |
| Abstention Formatting Test | PASS | Başarısız çıktılarda doğrulanmamış cevap ve kaynakların gösterilmemesi |
| Chatbot Callback Test | PASS | Soru aktarımı, mock cevap ve geçmişin yalnızca arayüzde tutulması |

Toplam: **5 test; 5 PASS; 0 FAIL; %100 başarı**. Son test sonuçları geliştiricinin bildirdiği çalıştırma sonucuna dayanmaktadır. Test CSV dosyası bu rapor hazırlanırken bağımsız olarak açılıp doğrulanmamıştır.

Çıktı: `reports/day_05_test_results.csv`.

**Kontrol sorusu 15 — Smoke Test ile kapsamlı otomatik test arasındaki fark nedir?** Smoke Test, bir uygulamanın temel işlevlerinin çalıştığını az sayıda senaryoyla gösterir. Kapsamlı otomatik testler ise bileşenlerin, hatalı girdilerin, sınır durumlarının ve entegrasyonların daha sistematik kontrolünü amaçlar. Üç Gradio demosu smoke test niteliğindedir; beş otomatik test belirli veri ve arayüz sözleşmelerini doğrular, bütün olası durumları kapsamaz.

**Kontrol sorusu 16 — Çalışan bir Gradio demosu production-ready olduğunu gösterir mi?** Hayır. Çalışan arayüz, yerel entegrasyonun temel işlevlerini yerine getirdiğini gösterir. Production readiness için anlamsal doğruluk, güvenlik, dayanıklılık, ölçeklenebilirlik, performans ve kullanım riskleri gibi alanların da uygun şekilde değerlendirilmesi gerekir. Mevcut ClauseFinder sürümü hukuki karar desteği için güvenilir bir production sistemi olarak kabul edilemez.

### Sistem sınırlamaları

- Final değerlendirme grubu tamamen kör bir holdout değildir; daha önce görüntülenen soru metinleri ve hariç tutulan iki eşleşme bu sınırlamanın parçasıdır.
- 50 final soru retrieval için kullanılmış, yalnızca beşinde uçtan uca RAG değerlendirmesi yapılmıştır. Manuel değerlendirme küçük örnekleme ve kullanılan katı etiketleme ölçütlerine bağlıdır.
- Her sorgu için tek etiketlenmiş gold corpus, alternatif geçerli kaynakları kapsamayabilir. Corpus'un tamamı arama index'inde bulunur.
- Yapısal doğrulama ve alıntı doğrulaması anlamsal doğruluğu garanti etmez. Q1'de kaynakla çelişen cevap final kullanıcı yanıtı olarak sunulmuştur.
- Koşullar, istisnalar ve farklı sözleşmeler arasındaki ayrımlar model tarafından eksik veya hatalı yorumlanabilir.
- Abstention Appropriateness %100 sonucu mevcut karar politikasına göre elde edilmiştir; tüm hatalı hukuki cevapların engellendiği anlamına gelmez.
- Session geçmişi LLM'e gönderilmediğinden önceki maddelere belirsiz atıflar bağımsız olarak cevaplanamayabilir.
- Latency tek yerel ortamda beş sorguyla ölçülmüştür. Model yüklenme durumu, donanım ve çıktı uzunluğu süreyi etkileyebilir; üretim ölçeğinde yük testi yapılmamıştır.
- FAISS pickle dosyası yalnızca güvenilir, projenin kendi oluşturduğu kaynaktan yüklenmelidir.
- Bu rapor sonuç tabloları, gösterilen tarayıcı çıktıları ve test sonucu bildirimi üzerinden hazırlanmıştır; GitHub repository ve tüm fiziksel çıktı dosyaları bağımsız olarak denetlenmemiştir.

### Sonuç

ClauseFinder TR, Türkçe sözleşme parçaları üzerinde çalışan, kaynak gösteren ve belirli yapısal güvenlik kontrolleri uygulayan yerel bir RAG prototipine dönüştürülmüştür. Final retrieval Recall@5 %84 ve MRR@5 0.664667 olarak ölçülmüştür. Beş soruluk RAG değerlendirmesinde üç cevap sunulmuş; bunların ikisi kısmen doğru, biri yanlış bulunmuştur. Sekiz alıntının yedisi kaynakta doğrulanmış, üç demo ve bildirilen beş otomatik test başarılı olmuştur.

Final test sonuçlarına göre model, prompt, Top-K, chunking veya abstention policy yeniden optimize edilmemiştir. Çalışmanın amacı mevcut sistemin performansını olduğu gibi ölçmek ve prototipin sınırlarını görünür hale getirmektir.

## İlgili proje çıktıları

```text
ClauseFinder/
├── app.py
├── src/
│   └── rag_pipeline.py
├── notebooks/
│   └── 05_final_evaluation_chatbot.ipynb
├── figures/
│   ├── chatbot_answer_demo.png
│   ├── chatbot_source_citation_demo.png
│   └── chatbot_abstention_demo.png
└── reports/
    ├── final_retrieval_predictions.jsonl
    ├── final_retrieval_metrics.csv
    ├── final_rag_predictions.jsonl
    ├── final_rag_evaluation.csv
    ├── final_rag_metrics.csv
    ├── chatbot_demo_results.csv
    ├── day_05_test_results.csv
    └── day_05_final_evaluation_chatbot.md
```
