---
base_model: google/flan-t5-small
base_model_relation: adapter
library_name: peft
pipeline_tag: summarization
language: en
datasets:
  - BioLaySumm/BioLaySumm2025-eLife
tags:
  - lora
  - seq2seq
  - biomedical-summarization
  - research-prototype
---

# HealthBrief — Model Kartı

**Sürüm:** V1 · **Değerlendirme:** 27 Kasım 2026 · **Belge güncellemesi:** 29 Kasım 2026  
**Durum:** Araştırma prototipi — gerçek kullanıma hazır değil.

HealthBrief, parametre verimli fine-tuning ile biyomedikal araştırmaların sade dilde özetlenmesini iyileştirmenin mümkün olup olmadığını araştırır. Model başarıyla eğitilmiş ve değerlendirilmiştir; bilimsel güvenilirliği kanıtlanmamıştır. Her özet insan incelemesi gerektirir. Klinik veya bilimsel karar destek sistemi değildir. Bu belgenin dili Türkçedir; değerlendirilen modelin girdi ve çıktı dili İngilizcedir.

## 1. Model bilgileri (Model Details)

| Özellik | Değer |
|---|---|
| Temel model | `google/flan-t5-small` |
| Mimari | T5 encoder–decoder / sequence-to-sequence |
| Yöntem | PEFT / LoRA, quantization yok |
| Adapter | `models/healthbrief_best_adapter/` |
| Seçilen checkpoint | `checkpoint-96` (epoch 3) |
| Final yüklemedeki base revision | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` |
| Temel model parametresi | 76.961.152 |
| Eğitilen LoRA parametresi | 344.064 (uyarlanmış modelin %0,4451'i) |
| Toplam parametre | 77.305.216 |
| Final inference'ta eğitilebilir parametre | 0 |
| Değerlendirilen dil | İngilizce |

Adapter temel modelden ayrı saklanır; eşleşen temel ağırlıklar ve kayıtlı tokenizer gereklidir. Aynı temel modelde adapter'ın devre dışı bırakılması zero-shot karşılaştırmasını tanımlar.

## 2. Kullanım amacı (Intended Use)

- İngilizce biyomedikal araştırma özetleme konusunda kontrollü eğitim ve araştırma deneyleri.
- Fine-tuning, decoding stratejileri, metrikler ve model hata örüntülerinin karşılaştırılması.
- Üretilen aday özetlerin özgün araştırma metniyle birlikte insan denetiminde incelenmesi.

## 3. Kapsam dışı kullanım (Out-of-Scope Use)

Tıbbi teşhis, tedavi önerileri, klinik triyaj, hastaya özel yönlendirme, otonom literatür yorumlama ve denetlenmemiş bilimsel iddiaların yayımlanması kapsam dışıdır. Üretilen özetler özgün makalenin, alan uzmanlığının veya klinik değerlendirmenin yerine geçmez. Diğer diller, klinik notlar ve hasta verileri değerlendirilmemiştir.

## 4. Veri seti (Dataset)

Veri: [BioLaySumm2025-eLife](https://huggingface.co/datasets/BioLaySumm/BioLaySumm2025-eLife). Kayıtlı revision: `144e9c785e3a309da804eb6786feb38e6596f390`.

| Ayrım | Orijinal veri | HealthBrief protokolü |
|---|---:|---|
| Train | 4.346 | 500 |
| Validation | 241 | 100 development; üretim değerlendirmesi için Dev-20 alt kümesi |
| Bağımsız final holdout | — | Orijinal validation'ın kalan örneklerinden 100 |
| Orijinal test | 142 | 100 örneklendi; referans temelli final değerlendirmede kullanılmadı |

İlk örneklemede seed 42 ve streaming buffer shuffle (1.000) kullanıldı. Revision ilk indirme sonrasında kaydedildi; ilk örnekleme çağrısında sabitlenmedi. Holdout'ta 100 boş olmayan referans ve normalize edilmiş 100 benzersiz SHA-256 makale kimliği bulundu. Train ve validation ile exact overlap sıfırdır. Yakın kopyalar veya temel modelin ön eğitimde aynı metinleri görmüş olması dışlanmamıştır. Holdout proje içi eğitim ve seçim kararlarından bağımsızdır; haricî klinik doğrulama kümesi değildir.

## 5. Veri hazırlama (Data Preparation)

Source Selection V1, tanınan Abstract ve Conclusion/Discussion/Results bölümlerini kullanır. Fallback, giriş metni ve sonuç belirteçleri içeren paragrafı seçer; tek kaynaklı fallback de mümkündür. Prompt ve özel tokenlar dahil bütçe seçilen bölümlere dağıtılır. Referans özetler kaynak bölümü seçiminde kullanılmaz.

Prompt (değiştirilmemiş İngilizce talimat, sonunda iki yeni satır): `Summarize the following biomedical research article in plain language for a general audience:`

- Encoder sınırı: prompt ve özel tokenlar dahil 512.
- Eğitim hedefi sınırı: 768; dinamik padding, loss'ta etiket padding değeri `-100`.
- Uzun makalelerde büyük bağlam kaybı vardır. İlk 10 örneklik denetimde her örnekte fallback kullanıldı; bölüm başlığı tespiti sınırlı kaldı.
- Final holdout girdileri 511–512 token (ortalama 511,88).

## 6. Fine-Tuning

| LoRA ayarı | Değer |
|---|---|
| Task | `SEQ_2_SEQ_LM` |
| Rank | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Hedef modüller | `q`, `v` |
| Bias | `none` |
| Uyarlanan projeksiyon | 48 |

Yalnızca düşük rank parametreleri optimize edildi. Temel parametrelerin dondurulduğu gözlendi; bütün temel ağırlıklar için eğitim öncesi/sonrası eksiksiz tensör eşitliği denetimi yapılmadı.

## 7. Eğitim konfigürasyonu (Training Configuration)

| Ayar | Değer |
|---|---|
| Epoch / optimizer adımı | 3 / 96 |
| Learning rate | 2e-4 |
| Optimizer / scheduler | AdamW / linear |
| Train micro-batch / eval batch | 4 / 4 |
| Gradient accumulation | 4 |
| Nominal effective batch | 16 (son accumulation grubu daha küçük) |
| Weight decay / gradient clipping | 0.0 / 1.0 |
| Eğitim hassasiyeti | BF16 mixed precision |
| Seed | 42 |
| Checkpoint seçimi | En yüksek Dev-20 ROUGE-L |

Checkpoint-96, Trainer ile ilk generation ayarlarında Dev-20 ROUGE-L 13.751730 değerini ve tam validation-100 teacher-forced loss 2.783029 değerini verdi. Bunlar geliştirme sonuçlarıdır, bağımsız test tahmini değildir. Training loss kayıtlarındaki normalizasyon farkının nedeni doğrulanmamış; ham değerler yeniden ölçeklendirilmemiştir.

## 8. Değerlendirme (Evaluation)

İki model aynı holdout kaynakları, kayıtlı tokenizer, Config C, batch size 4 ve CUDA BF16 autocast ile değerlendirildi. Geçersiz çıktılar dahil model başına 100 örnek korundu. ROUGE-1/2/L, stemming uygulanmış 0–100 ölçeğinde F1 skorlarıdır. Toplulaştırma yöntemi geliştirme aşamasıyla aynıdır; ancak holdout tam referans özetleri, Dev-20 ise tokenize edilip decode edilen referansları kullanmıştır. Bu nedenle iki kümenin karşılaştırması tam eş koşullu değildir.

| Metrik | Zero-shot Dev-20 C | LoRA Dev-20 C | Zero-shot Holdout-100 C | LoRA Holdout-100 C |
|---|---:|---:|---:|---:|
| ROUGE-1 | 5.140493 | 26.044892 | 4.656008 | 26.067595 |
| ROUGE-2 | 1.484483 | 5.502064 | 1.084190 | 5.503472 |
| ROUGE-L | 4.085911 | 14.671474 | 3.746519 | 14.359853 |
| Ortalama içerik tokenı | 27.45 | 201.25 | 26.11 | 213.93 |
| Erken EOS (%) | 100 | 75 | 100 | 60 |
| Uzunluk sınırına ulaşma (%) | 0 | 25 | 0 | 40 |
| Repeated trigram ratio (0–1) | 0 | 0 | 0.000400 | 0.000559 |
| Boş çıktı | 0 | 0 | 0 | 0 |

Toplulaştırılmış holdout ROUGE-L farkı +10.613334 puandır. Makale bazlı eşleştirilmiş aritmetik ortalama fark 10.605737; seed 42 ile 1.000 eşleştirilmiş percentile bootstrap tekrarında ortalama 10.596205, standart hata 0.345315 ve %95 aralık [9.940739, 11.230661] olarak hesaplandı. LoRA 98/100, zero-shot 2/100 makalede daha yüksek ROUGE-L elde etti. Aralık makalelerin bağımsızlığı varsayımı altında örnekleme belirsizliğini gösterir; bilimsel doğruluk veya eğitim koşuları arasındaki değişkenliği ölçmez.

Model bazlı ortalama inference süresi ve kapsamlı geçersiz çıktı oranı ölçülmedi. Birleşik generation hücresi yaklaşık 109,1 saniye sürdü; model bazlı gecikme karşılaştırması değildir. Sıfır boş çıktı tüm çıktıların geçerli olduğu anlamına gelmez.

## 9. Üretim konfigürasyonu (Generation)

Config C, holdout değerlendirmesinden önce development sonuçlarıyla seçildi. Holdout üzerinden yeniden checkpoint veya config seçilmedi.

| Parametre | Değer |
|---|---|
| Source selection | V1 |
| Max input | 512 |
| `max_length` | 256 decoder konumu (başlangıç tokenı dahil) |
| `max_new_tokens` | None |
| `num_beams` | 1 |
| `no_repeat_ngram_size` | 3 |
| `repetition_penalty` | 1.0 |
| `do_sample` | False |
| `forced_eos_token_id` | None |
| `use_cache` | None |
| Final değerlendirme hassasiyeti | CUDA BF16 autocast; kayıtlı parametreler FP32 |

Kısıtlı greedy decoding, Dev-20 LoRA tekrar oranını A'da 0.956754'ten C'de 0'a, erken EOS oranını %10'dan %75'e taşıdı. Bu sonuç anlamsal tekrarların yokluğunu veya bilimsel doğruluğu garanti etmez. Tanısal trigram hesabı özel tokenları çıkarırken üretim engeli ham token dizisine uygulanır; bu yüzden tanısal tekrar oranı sıfırdan farklı olabilir. Uzunluk sınırında durmak doğal erken EOS değildir.

Inference paketi tek makalelik çağrıları, CPU FP32 ve destekleyen CUDA cihazlarında BF16 autocast'i destekler. Her iki yol 29 Kasım gerçek model smoke testini geçti. CPU ve tekli üretim, değerlendirilen batch-4 CUDA koşulundan farklıdır ve farklı tokenlar üretebilir. Dondurulmuş JSON `use_cache=None` kaydını taşır; önceki `True` belge kaydı yanlıştı. Etkin çalışma zamanı cache davranışı ayrıca ölçülmedi. Tutarsızlığı gidermek için konfigürasyon değiştirilmedi.

## 10. Bilimsel kaynak sadakati (Factual Consistency)

Deterministik seçilen 10 holdout makalesi (18, 31, 42, 50, 55, 62, 79, 82, 93, 94) iki model için Config C altında incelendi. Makale kimlikleri sıralanarak seed 42 ile, skorlar kullanılmadan seçildi; toplu otomatik sonuçlar daha önce görülmüştü. Seçilen çıktılar nitel olarak incelenmeden önce 30 temel bulgu tanımlandı.

İddialar modelin gördüğü girdi ve tam makale açısından ayrı ayrı `Supported` (desteklenen), `Contradicted` (çelişen), `Not Verifiable` (doğrulanamayan) ve `Uninterpretable` (anlamlandırılamayan) olarak etiketlendi. Doğrulanamayan iddia otomatik olarak yanlış sayılmaz. Oranlarda anlamlandırılamayan kayıtlar paydadan çıkarılır ve ayrıca belirtilir.

| Metrik | Zero-shot C | LoRA C |
|---|---:|---:|
| Değerlendirilebilir iddia | 13 | 48 |
| Girdi: desteklenen / çelişen / doğrulanamayan | 8 / 5 / 0 | 17 / 17 / 14 |
| Tam makale: desteklenen / çelişen / doğrulanamayan | 8 / 5 / 0 | 17 / 18 / 13 |
| Girdi ve tam makale desteklenme oranı (%) | 61.54 | 35.42 |
| Tam makale çelişki oranı (%) | 38.46 | 37.50 |
| Anlamlandırılamayan kayıt | 1 | 12 |
| Tam aktarılan temel bulgu / 30 | 0 | 0 |
| Kısmen aktarılan bulgu / 30 | 2 | 7 |
| Tam makaleyle çelişki içeren özet / 10 | 3 | 8 |
| Terminoloji hatalı özet / 10 | 2 | 10 |
| Ciddi tekrarlı özet / 10 | 0 | 0 |
| Eksik özet / 10 | 10 | 10 |
| Anlamlandırılamayan ifade içeren özet / 10 | 1 | 10 |

LoRA'nın girdide doğrulanamayan bir iddiası tam makalede çelişen olarak etiketlendi; hiçbiri desteklenene dönüşmedi. Katı kapsam ölçütünde kısmi aktarımlar tam sayılmaz. İddia ve özet adetleri farklı ölçüm birimleridir. Etiketleme yapay zekâ desteklidir; bağımsız biyomedikal uzman doğrulaması veya değerlendiriciler arası uyum ölçümü yapılmamıştır. Sonuçlar keşifseldir ve genel bilimsel doğruluk oranı olarak sunulamaz.

Gözlenen hata türleri: desteklenmeyen tedavi iddiaları, yanlış nedensellik yönü, sayısal tutarsızlık, terminoloji karışıklığı, aşırı genelleme ve varlık-rol hataları. Daha yüksek ROUGE ve daha uzun çıktı bilimsel güvenilirlik artışını kanıtlamadı.

## 11. Bilinen sınırlılıklar (Known Limitations)

- Kısıtlı kaynak bağlamı, sezgisel bölüm ayrıştırması ve olası kaynak–referans uyumsuzluğu.
- 500 makalelik tek küçük model koşusu; farklı seed veya kapasite deneyi yapılmadı.
- Sözcüksel iyileşmeye rağmen ciddi bilimsel ve terminolojik hatalar, eksik kapsam.
- LoRA holdout çıktılarının %40'ı üretim sınırına ulaştı; erken EOS bile eksiksizliği kanıtlamaz.
- Uzman denetimli release güvenlik doğrulaması, haricî alan testi ve production gecikme ölçümü yok.
- Görev tanımı dışında genel okuyucu için yeterli okunabilirlik kanıtlanmadı; ayrı okunabilirlik değerlendirmesi yapılmadı.
- Tarihsel eğitim revision sabitlemesi ve tüm temel ağırlıkların birebir eşitliği kanıtlanmadı.

## 12. Yeniden üretilebilirlik (Reproducibility)

| Bileşen | Kayıtlı değer |
|---|---|
| Python | 3.14.4 |
| PyTorch | 2.14.1+cu130 (kayıtlı ortam) |
| Transformers | 5.14.1 |
| PEFT | 0.22.0 |
| Datasets | 5.1.0 (kayıtlı eğitim ortamı) |
| CUDA | 13.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Seed | 42 |
| Config | `configs/final_inference_config.json` |
| Config SHA-256 | `b2a97efb8e480cdf168288167c9673cbbffd5cfdb4e9e4f03f69d9fb65eaaa39` (29 Kasım'da cuma manifestiyle eşleşti) |
| Tokenizer | `models/healthbrief_best_adapter/` içinde kayıtlı |

Final base revision açıkça sabitlendi. İlk eğitim yükleme çağrısında revision sabit değildi; bu nedenle tarihsel eğitim kaynağı tam doğrulanmış değildir. Seed tek başına deterministik GPU davranışını garanti etmez.

Reload doğrulaması sabit validation örneğinde decode edilmiş özet ve içerik token sayısını yeniden üretti. `tie_word_embeddings=True` olmasına karşın `shared.weight` ve LM head ağırlıklarının farklı olduğu ve bağlanmadığı bildirildi; elle yeniden bağlama yapılmadı. Kontrollü development deneyinde Trainer 20/20 örnekte autocast kapalı FP32 yoluyla, manuel inference 20/20 örnekte BF16 autocast yoluyla eşleşti; yollar arası 3/20 farklıydı. Eğitim ve üretim precision'ı farklı kavramlardır. Final değerlendirme BF16 autocast kullanır. Paket, validation örneği 7'de kayıtlı notebook input IDs ve attention mask ile CPU ve CUDA'da eşleşti. Bu, bütün olası kaynaklar için değil yalnızca o örnek için uyumu doğrular. Statik metadata ve dosya kontrolleri adapter/tokenizer'ın tarihsel kimliğini kriptografik olarak kanıtlamaz.

### Teknik doğrulama — 29 Kasım 2026

| Kontrol | Kayıtlı sonuç |
|---|---|
| CPU FP32 validation smoke test | 41/41 PASS |
| CUDA BF16 validation smoke test | 41/41 PASS |
| Final pytest | 12/12 PASS (28,75 sn) |
| Frozen config hash karşılaştırması | PASS |
| Final sayısal CSV denetimi | 7/7 PASS |
| Kayıtlı config / dosya metadata kontrolleri | 12/12 PASS |

Pytest kapsamı: model yükleme, konfigürasyon bütünlüğü, holdout bütünlüğü, exact data leakage, referansların varlığı, tahmin adedi, metrik geçerliliği, ROUGE yeniden üretilebilirliği, generation uzunluğu, tekrar metrikleri, adapter reload ve rapor tutarlılığı. İlk koşuda 10 test geçti, iki test `generated_ids` sütunu olmadığı için başarısız oldu. Notebook belleğindeki özgün diziler CSV'ye eklendi; holdout yeniden üretilmedi, metrikler değiştirilmedi ve testler gevşetilmedi. Son koşuda tümü geçti. Terminal sonucu doğrulandı; yerel `final_test_results.csv` içeriği bağımsız olarak incelenmedi.

| Sabit validation örneği 7 | CPU FP32 | CUDA BF16 |
|---|---:|---:|
| Girdi tokenları | 512 | 512 |
| İçerik tokenları | 224 | 255 |
| Erken EOS | True | False |
| Uzunluk sınırına ulaştı | False | True |
| Repeated trigram ratio | 0.0 | 0.0 |
| Requires review | True | True |
| Gözlenen model yükleme süresi (sn) | 0.5686 | 0.6261 |
| Gözlenen tek tahmin süresi (sn) | 5.2393 | 5.2329 |

Süreler tek smoke test ölçümüdür; ortalama gecikme veya kontrollü donanım benchmark'ı değildir. Donanım ve precision birlikte değiştiğinden fark yalnızca birine bağlanamaz. CUDA üretimi EOS olmadan sınıra ulaşmıştır; doğru kaydedildiğinde bu teknik test hatası değil model davranışıdır. PASS bilimsel içerik onayı değildir.

Son gözlenen reproducibility audit 24 satır içeriyordu: 19 PASS, 3 UNVERIFIED, 1 LIMITATION, 1 FAIL. Tarihsel model ve veri revision geçmişi doğrulanamadı; precision'lar arası token eşitliği sınırlılığı biliniyor; teknik rapordaki `use_cache=True` kayıtlı null değeriyle çelişiyordu. Model Card cache alanı o denetimde doğrulanamamıştı ve 14 belge-metrik kontrolü son çıktıda yoktu. Bu kart kendi cache kaydını düzeltir; Day 05 raporu ve audit CSV geçmiş kayıtlar olarak bu görevde değiştirilmemiştir. Tamamen temiz denetim veya GitHub commit doğrulaması iddia edilmez.

## 13. Lisans ve paylaşım (License)

- Temel model: Apache License 2.0; [sabit model revision'ında](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) önceki lisans incelemesinde doğrulandı. Yeniden dağıtımda geçerli lisans, atıf ve bildirim yükümlülükleri karşılanmalıdır.
- Veri seti: [kayıtlı revision README'sinde](https://huggingface.co/datasets/BioLaySumm/BioLaySumm2025-eLife/blob/144e9c785e3a309da804eb6786feb38e6596f390/README.md) açık veri seti lisans alanı bulunmadığı önceki incelemede kaydedildi. [eLife koşulları](https://elifesciences.org/terms) aksi belirtilmedikçe makalelere genel olarak CC BY uygular; tekil makale lisansları, atıf ve veri seti yeniden dağıtım koşulları ayrıca doğrulanmalıdır.
- HealthBrief adapter ve kodu: mevcut kanıtlarda ayrı proje lisansı belirlenmemiştir. Adapter lisansı temel model lisansından otomatik çıkarılamaz. Ağırlıkların, verilerin ve kaynak içeren raporların herkese açık paylaşımı hak incelemesine bağlıdır. Ham makaleler ve referans özetler herkese açık repoya eklenmemelidir. Üretilen özetler ve kanıt alıntıları da kaynak içerebilir.

## 14. Etik değerlendirme (Ethical Considerations)

Hatalı biyomedikal iddialar araştırma yorumunu çarpıtabilir. Her özet, özellikle tedavi etkinliği, popülasyon, nedensellik, sayısal sonuçlar ve deney sınırlılıkları yönünden özgün araştırmayla karşılaştırılmalıdır. EOS veya tekrar sonucundan bağımsız olarak her tahminde inceleme işareti zorunludur. Bu deneysel değerlendirme hastaya yönelik, klinik veya otonom bilimsel kullanıma onay vermez.

## 15. Yayımlama durumu (Release Status)

| Karar | Durum |
|---|---|
| Başarıyla eğitildi | Evet |
| Başarıyla değerlendirildi | Evet, belgelenen protokol kapsamında |
| Teknik smoke ve regression testleri | CPU 41/41, CUDA 41/41, pytest 12/12 (29 Kasım) |
| Bilimsel olarak güvenilir | Kanıtlanmadı |
| Araştırma prototipi belgelemesi | APPROVED — sınırlılıklar ve hak incelemesiyle |
| Production deployment | REJECTED |
| Production-ready | False |

Yeni eşikler belirlenmedi, yeniden eğitim veya holdout temelli checkpoint/config değişikliği yapılmadı. Gelecekteki kaynak seçimi, veri ölçekleme, kapasite ve decoding deneyleri yeni development protokolü ve bağımsız holdout gerektirir. Bkz. [future_experiment_plan.md](future_experiment_plan.md).

### Kaynaklar ve proje kanıtları

- [Hugging Face model kartları](https://huggingface.co/docs/hub/en/model-cards)
- [PEFT checkpoint formatı](https://huggingface.co/docs/peft/main/developer_guides/checkpoint)
- [BioLaySumm araştırma görevi](https://biolaysumm.org/)
- Yerel raporlar: `day_02_peft_lora_preparation.md`, `day_03_lora_training.md`, `day_04_peft_inference_factuality.md`, `final_holdout_metrics.csv`, `holdout_bootstrap.csv`, `final_factual_consistency.csv`, `final_factuality_summary.csv`, `reliability_scorecard.csv`, `release_decision.csv`, `inference_smoke_test.csv`, `final_test_results.csv`, `reproducibility_audit.csv`, `week_07_final_review.md`.
