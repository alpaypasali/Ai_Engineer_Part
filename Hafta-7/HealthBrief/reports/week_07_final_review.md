# HealthBrief — 7. Hafta Final Teknik Değerlendirmesi

**Tarih:** 29 Kasım 2026 · **Sürüm:** V1 · **Kapsam:** 23–29 Kasım 2026

> **Nihai karar:** Araştırma prototipi olarak belgeleme onaylandı (APPROVED). Production deployment reddedildi (REJECTED). Teknik eğitim ve test başarısı bilimsel güvenilirliğin kanıtı değildir.

## 1. Amaç ve çalışma özeti

Bu hafta uzun İngilizce biyomedikal araştırma metinlerini sadeleştirmek amacıyla FLAN-T5-small modeli PEFT/LoRA ile uyarlandı. Veri analizi, Lead-3 ve zero-shot baseline'ları, kaynak seçimi, tokenization, model eğitimi, checkpoint seçimi, decoding deneyleri, bağımsız holdout değerlendirmesi ve bilimsel iddia incelemesi gerçekleştirildi. Son aşamada inference paketi, otomatik testler ve teknik dokümantasyon hazırlandı. Pazar günü model yeniden eğitilmedi, yeni veri kullanılmadı ve holdout üzerinden hiperparametre seçilmedi. Cumartesi günkü bağımsız çalışma bu raporun kapsamı dışındadır.

## 2. Görev 7.1 — Final Project Scorecard

| Alan | Başarı kriteri | Durum | Kanıt / açıklama |
|---|---|---|---|
| Data Analysis | Veri analizleri tamamlandı | TAMAMLANDI | Veri kalitesi, uzunluk, truncation ve sıkıştırma analizleri |
| Baseline | İki baseline değerlendirildi | TAMAMLANDI | Lead-3 ve zero-shot FLAN-T5-small, Dev-20 |
| PEFT | LoRA yapılandırıldı | TAMAMLANDI | r=8, alpha=16, q/v; 344.064 eğitilebilir parametre |
| Training | 3 epoch tamamlandı | TAMAMLANDI | Trainer state: epoch=3.0, global_step=96 |
| Checkpoint | En iyi checkpoint seçildi | TAMAMLANDI | Dev-20 ROUGE-L 13.751730, checkpoint-96 |
| Inference | Kaydedilen adapter çalışıyor | PASS | Gerçek model: CPU 41/41, CUDA 41/41 smoke test |
| Evaluation | 100 bağımsız holdout örneği | TAMAMLANDI | 200 kayıt, aynı kaynaklar ve Config C; exact overlap sıfır |
| Factuality | Bilimsel hatalar incelendi | TAMAMLANDI — güvenilirlik yetersiz | 10 makale, 20 özet, 74 iddia/değerlendirme kaydı; 30 temel bulgu |
| Reproducibility | Konfigürasyonlar doğrulandı | KISMEN DOĞRULANDI | Config hash eşleşti; 12 metadata kontrolü ve 7 metrik kontrolü geçti; belge denetimi ve tarihsel revision belirsizlikleri sürüyor |
| Automated Tests | Testler çalıştırıldı | PASS — 12/12 | `python -m pytest tests/ -v`: 28,75 sn, 0 başarısız |
| Model Card | Tamamlandı | HAZIR | Türkçe, 15 bölüm; yerel projeye son sürümün yerleştirilmesi burada doğrulanmadı |
| README | Tamamlandı | HAZIR | Türkçe, 10 bölüm; yerel projeye son sürümün yerleştirilmesi burada doğrulanmadı |
| GitHub | Commit doğrulandı | UNVERIFIED | Commit SHA, push çıktısı veya ilgili commit kaydı sunulmadı |

**Değerlendirme:** Teknik proje aşamalarının büyük bölümü tamamlandı. Ancak GitHub yayımlaması ve tüm belge bütünlüğü doğrulanmış bir teslim olarak gösterilemez. Bilimsel doğruluk analizinin tamamlanmış olması modelin güvenilirlik kriterlerini karşıladığı anlamına gelmez.

### Test ve denetim özeti

| Kontrol | Sonuç |
|---|---|
| İlk pytest çalıştırması | 10 PASS, 2 FAIL (33,52 sn) |
| Son pytest çalıştırması | 12 PASS, 0 FAIL (28,75 sn) |
| CPU FP32 smoke test | 41/41 PASS |
| CUDA BF16 smoke test | 41/41 PASS |
| Frozen config SHA-256 | PASS |
| Final sayısal CSV denetimi | 7/7 PASS |
| Kayıtlı config ve dosya metadata denetimi | 12/12 PASS |
| Son görülen reproducibility audit | 24 kayıt: 19 PASS, 3 UNVERIFIED, 1 LIMITATION, 1 FAIL |
| İlk artifact manifest | 18/18 kayıt geçti; `src/predict.py` ve `reports/model_card.md` listede yoktu |

İlk pytest koşusunda generation length ve repetition metrics testleri, tahmin CSV'sinde `generated_ids` sütunu olmadığı için `AttributeError` verdi. Notebook belleğindeki gerçek 200 token dizisi, `sample_id`, `article_id` ve `model` ile eşleştirilerek CSV'ye eklendi. Holdout yeniden üretilmedi, metrikler değiştirilmedi, test kriterleri gevşetilmedi. Ardından 12 testin tamamı geçti. Bunlar teknik kontrollerdir; bilimsel doğruluğun otomatik onayı değildir. `final_test_results.csv` yazma mekanizması tanımlıydı, ancak yerel dosyanın içeriği ayrıca görülmedi. CPU ve CUDA smoke testleri aynı rapor yoluna yazıldığından yerel CSV son koşuyu içeriyor olabilir; her iki koşunun terminal kanıtı mevcuttur.

Son artifact manifest, başlangıç anındaki kayıtlı dosyaların varlığını ve boş olmadığını gösteriyordu. Daha sonra inference kodu, tahmin CSV'si, notebook ve belgeler değişti; final paket için tüm dosya hash'lerinin güncel olduğuna dair yeni kanıt yoktur. Frozen config ise önceki manifestteki hash ile birebir eşleşti. Son audit çıktısında 14 belge-metrik kontrolü bulunmadığından bunların tamamlandığı iddia edilmez. Day 05 raporunda `use_cache=True`, dondurulmuş JSON'da `None` kayıtlıdır. Güncel Model Card ve README doğru kayıtlı değeri açıklamaktadır; eski rapor ve audit CSV bu görevde değiştirilmemiştir.

## 3. Deney sonuçlarının özeti

### 3.1 Veri ve model

| Bileşen | Değer |
|---|---|
| Veri seti | BioLaySumm/BioLaySumm2025-eLife |
| Train / validation / bağımsız holdout | 500 / 100 / 100 |
| Orijinal test | 100 örneklendi; referans yok, final ROUGE için kullanılmadı |
| Kaynak / hedef token sınırı | 512 / 768 (eğitim) |
| Model | google/flan-t5-small |
| Toplam / eğitilen LoRA parametresi | 77.305.216 / 344.064 (%0,4451) |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Epoch / optimizer adımı | 3 / 96 |
| Learning rate | 2e-4 |
| Seed | 42 |
| Seçilen model | checkpoint-96 / healthbrief_best_adapter |
| Final üretim | Config C, max_length=256, num_beams=1, no_repeat_ngram_size=3, repetition_penalty=1.0, do_sample=False |
| Hassasiyet | Eğitim BF16 mixed precision; final CUDA BF16 autocast |

### 3.2 Bağımsız holdout — 100 makale, 200 özet

| Metrik | Zero-Shot C | LoRA C |
|---|---:|---:|
| ROUGE-1 | 4.656008 | 26.067595 |
| ROUGE-2 | 1.084190 | 5.503472 |
| ROUGE-L | 3.746519 | 14.359853 |
| Ortalama içerik tokenı | 26.11 | 213.93 |
| Erken EOS | %100 | %60 |
| Maksimum uzunluk oranı | %0 | %40 |
| Repeated trigram ratio (0–1) | 0.000400 | 0.000559 |
| Boş çıktı | 0/100 | 0/100 |

Makale bazlı eşleştirilmiş ortalama ROUGE-L farkı +10.605737 puandır. 1.000 paired percentile bootstrap tekrarı (seed 42), ortalama 10.596205 ve %95 güven aralığı [9.940739, 11.230661] verdi. LoRA 98/100, zero-shot 2/100 makalede üstün geldi. Toplulaştırılmış ROUGE-L farkı +10.613334 puandır; bu iki hesap farklı toplulaştırma yöntemleri nedeniyle aynı olmak zorunda değildir. Güven aralığı bilimsel doğruluk veya yeni eğitim koşularının belirsizliğini ölçmez.

### 3.3 Bilimsel doğruluk — 10 makale, 20 özet

| Metrik | Zero-Shot C | LoRA C |
|---|---:|---:|
| Değerlendirilebilir iddia | 13 | 48 |
| Desteklenen iddia (girdi ve tam makale) | 8 | 17 |
| Desteklenen iddia oranı | %61,54 | %35,42 |
| Tam makaleyle çelişen iddia | 5 | 18 |
| Tam makale çelişki oranı | %38,46 | %37,50 |
| Tam makalede doğrulanamayan iddia | 0 | 13 |
| Anlamlandırılamayan kayıt | 1 | 12 |
| Çelişki içeren özet | 3/10 | 8/10 |
| Terminoloji hatalı özet | 2/10 | 10/10 |
| Eksiksiz aktarılan temel bulgu | 0/30 | 0/30 |
| Kısmen aktarılan bulgu | 2/30 | 7/30 |
| Ciddi tekrar içeren özet | 0/10 | 0/10 |
| Eksik özet | 10/10 | 10/10 |

Oranlar değerlendirilebilir iddialar üzerinden hesaplanır; anlamlandırılamayan kayıtlar ayrıca raporlanır. 74 kayıt, 61 değerlendirilebilir iddia ve 13 anlamlandırılamayan kayıttan oluşur. İddia adedi ile özet adedi farklı birimlerdir. Etiketleme yapay zekâ desteklidir, bağımsız biyomedikal uzman doğrulaması yoktur. Seçim skor bağımsızdır ancak toplu metrikler daha önce görülmüştür; inceleme tamamen kör değildir. Katı kapsam ölçütü kısmi bulguları tam saymaz. Bulgular tüm araştırma alanlarına genellenemez.

## 4. Görev 7.2 — Teknik çıkarımlar

### Soru 1 — Fine-Tuning: LoRA neyi iyileştirdi, hangi sorunları çözmedi?

LoRA, tüm temel model ağırlıklarını optimize etmek yerine 344.064 düşük rank parametresini eğiterek parametre verimli bir uyarlama sağladı. Config C altında aynı 100 kaynak ve referansla yapılan karşılaştırmada ROUGE-1 4.656008'den 26.067595'e, ROUGE-2 1.084190'dan 5.503472'ye, ROUGE-L 3.746519'dan 14.359853'e yükseldi. Eşleştirilmiş bootstrap aralığı sıfırı içermiyor; gözlenen örneklemde sözcüksel örtüşme artışı istatistiksel olarak destekleniyor.

Buna karşılık LoRA çıktıları ortalama 213,93 token ile daha uzun oldu ve %40'ı uzunluk sınırına ulaştı. Bilimsel kaynak sadakati, nedensellik, terminoloji, doğru sonlanma ve eksiksiz bilgi aktarımı çözülmedi. LoRA daha fazla desteklenen iddia üretti (17'ye karşı 8) fakat desteklenen iddia oranı %35,42'de kaldı. Tam makaleyle çelişen iddia sayısı 18 ve çelişki içeren özet sayısı 8/10 oldu.

Dev-20'de ciddi trigram tekrarının azalması yalnızca LoRA eğitimine atfedilemez: aynı checkpoint ile decoding A → C geçişinde tekrar oranı 0.956754'ten 0'a indi, erken EOS %10'dan %75'e çıktı. Model ağırlıkları sabitti. Böylece fine-tuning'in referansla örtüşmeyi, decoding kısıtlarının ise üretim davranışını etkilediğini ayrı deneylerle gözlemledik. İkisi de bilimsel doğruluğu garanti etmedi.

### Soru 2 — Training vs Inference: Loss azalması neden daha iyi bilimsel özet garantisi değil?

| Epoch | Son loglanan train loss | Dev-20 loss | Validation-100 loss | Trainer Dev-20 ROUGE-L |
|---:|---:|---:|---:|---:|
| 1 | 11.319637 | 2.806842 | 2.825991 | 7.897638 |
| 2 | 11.161538 | 2.771235 | 2.790776 | 13.239314 |
| 3 | 11.091480 | 2.763699 | 2.783029 | 13.751730 |

Eğitimde teacher forcing ile decoder önceki doğru referans tokenlarına koşullanarak bir sonraki tokenı tahmin eder. Loss, hedef tokenların olasılıklarını değerlendirir. Inference sırasında ise referans decoder'a verilmez; model kendi ürettiği önceki tokenları kullanır. Yanlış bir token sonraki adımlara taşınabilir ve hata birikebilir (exposure bias).

Örneğin referansta bir protein tümör büyümesini azaltıyor olabilir. Model inference'ta yanlışlıkla 'artırıyor' seçerse sonraki cümleleri de bu yanlış nedensellik üzerine kurabilir. Düşük loss, bu tür tek ama kritik bilimsel tersine dönüşleri önlemeye yönelik özel bir doğrulama mekanizması değildir. Ayrıca model yalnızca 512 tokenlık kaynak görürken referansın bazı gerçek bulguları bu bağlamın dışında kalabilir.

Kendi sonuçlarımızda validation-100 loss 2.825991'den 2.783029'a düştü; buna rağmen final LoRA bilimsel incelemesinde terminoloji hataları ve ciddi kapsam eksikliği görüldü. Epoch 2 → 3 arasında ROUGE-2 de 1.691660'dan 1.685329'a hafifçe düştü. Bu, her generation metriğinin loss ile aynı yönde değişmediğini gösterir.

Train loss tablosu epoch ortalaması değil son log aralığıdır. Training/evaluation loss arasında yaklaşık dört kat kayıt farkı vardı; gradient accumulation ile ilişkili bir normalizasyon etkisi olabileceği düşünüldü ancak nedeni doğrulanmadı. Ham değerleri dört ile bölmedik ve iki loss büyüklüğünü doğrudan karşılaştırmıyoruz. Azalan validation loss da tek başına overfitting olmadığını kanıtlamaz.

### Soru 3 — Evaluation: ROUGE-L artarken bilimsel güvenilirliğin düşük olduğunu hangi kanıtlarla gördük?

ROUGE-L, referans ve tahmin arasındaki en uzun ortak alt diziyi temel alan sözcüksel bir metriktir. Bilimsel ilişkinin doğru yönde kurulup kurulmadığını veya sayısal bulgunun korunup korunmadığını doğrudan doğrulamaz. Bu nedenle aynı 10 makalede iki modelin iddialarını hem görülen girdiye hem de tam makaleye göre ayrı etiketledik.

Kanıtlar: LoRA'nın ROUGE-L değeri 14.359853 olmasına rağmen desteklenen iddia oranı %35,42, tam makaleyle çelişen iddia sayısı 18, terminoloji hatalı özet sayısı 10/10 ve tam temel bulgu kapsamı 0/30 olarak gözlendi. Zero-shot desteklenme oranı daha yüksek (%61,54), fakat onun da 5 çelişkili iddiası ve 0/30 tam kapsamı vardır. LoRA'nın çelişki oranı %37,50 ile zero-shot %38,46'dan biraz düşüktür; mutlak çelişki sayısı ve etkilenen özet sayısı daha yüksektir. Bu ayrım nedeniyle yalnızca tek bir oranla model seçilmedi.

Önceki hata analizinden örnekler (değerlendirme kayıtlarında ayrıştırılmış iddialar):

| Örnek | Model | Gözlenen hata | Teknik yorum |
|---|---|---|---|
| 18 | LoRA | Yapısal bulgudan doğrulanamayan tedavi iddiası | Tedavi etkinliği kaynakla kurulmadı; Not Verifiable, otomatik yanlış demek değildir. |
| 42 | Zero-shot | Yetişkin LepR reaktivasyonunu kalıcı obezitenin nedeni olarak aktarma | Kaynak erken yaşam eksikliğini neden olarak gösteriyordu; nedensellik/zaman karışıklığı. |
| 50 | LoRA | RNA uzunluğunu tek nükleotit olarak aktarma | Kaynak 26–45 nt aralığını belirtiyordu; sayısal tutarsızlık. |
| 55 | LoRA | Beta-alanine taşıyıcısını nörotransmitter olarak tanımlama | Terminoloji ve varlık rolü karışıklığı. |
| 62 | LoRA | Belirli Ctnnb1 mutantına ilişkin bulguyu genelleme | Girdide doğrulanamayan iddia tam makalede çelişen oldu; deney koşulu kaybı. |
| 94 | LoRA | TTP'yi transkripsiyon düzenleyicisi olarak tanımlama | TTP ile MyoD'nin rolleri karıştırıldı. |

Bu örnekler hata tiplerini göstermek için seçildi; sıklık tahmini değildir. Nedenleri kontrollü deneylerle kesin teşhis edilmedi. Kaynakta bulunmayan iddiaları otomatik hallucination saymadık. LoRA'nın girdide doğrulanamayan 14 iddiasından biri tam makalede çelişen, 13'ü yine doğrulanamayan olarak kaldı. Hiçbiri desteklenene dönüşmedi.

Sonuç: Referans benzerliği, kaynak sadakati ve önemli bulgu kapsamı ayrı kalite boyutlarıdır. Bilimsel güvenilirlik kanıtlanmamış ve production deployment reddedilmiştir.

### Soru 4 — Engineering: FP32/BF16 farkı yeniden üretilebilirlik hakkında ne öğretti?

| Kontrollü Dev-20 karşılaştırması | Sonuç |
|---|---|
| Trainer ile FP32 token dizileri | 20/20 eşleşti |
| Manuel inference ile BF16 token dizileri | 20/20 eşleşti |
| FP32 ile BF16 token dizileri | 17/20 eşleşti; 3/20 farklı |
| Farklı örnekler | 45, 49, 75 |
| Trainer ROUGE-L (FP32 ile eşleşen) | 13.751730 |
| Manuel inference ROUGE-L (BF16) | 13.274526 |

Perşembe günü girdi tokenları, attention mask, referans decode ve incelenen generation ayarları eşleşmesine rağmen üç örnekte çıktı dizileri farklıydı. İlk farklı örnek 45, sıfır tabanlı token konumu 2, Trainer token ID 3 ve manuel token ID 454'tü. Kontrollü precision karşılaştırması, farkın FP32/BF16 yürütme yoluyla ilişkili olduğunu destekledi; ayrışan logit'ler doğrudan ölçülmedi.

Greedy decoding rastgele sampling kullanmasa bile yakın logit değerleri farklı yuvarlama ve hesaplama yollarıyla farklı sıralanabilir. Bir tokenın değişmesi sonraki tokenların bağlamını değiştirir. Aynı seed yalnızca rastgelelik kaynaklarının bir bölümünü kontrol eder; tüm GPU kernel'lerini, yazılım sürümlerini, batch boyutunu ve sayısal hassasiyeti eşitlemez.

Pazar günkü sabit validation örneği 7'de CPU FP32 224 içerik tokenıyla EOS üretti; CUDA BF16 255 içerik tokenıyla sınıra ulaştı ve EOS üretmedi. Her ikisi de 41/41 teknik kontrolü geçti. Donanım ve precision birlikte değiştiği için bu ikinci karşılaştırma farkın yalnızca precision'dan kaynaklandığını kanıtlamaz.

Yeniden üretilebilirlik için veri ve model revision'ı, adapter, tokenizer, source selection sürümü, seed, training/inference precision, generation config ve ortam bilgileri birlikte kayıt altına alınmalıdır. İlk eğitim çağrısında model revision'ının açıkça pinlenmemiş olması ve veri revision'ının ilk örnekleme sonrasında kaydedilmesi tarihsel kanıt sınırlarıdır. Final model revision'ı sabitlenmiş ve config SHA-256 önceki manifest ile eşleşmiştir; bu, bütün tarihsel eğitimin yeniden üretilebildiğini kanıtlamaz. Kayıtlı aynı tahminler ve referanslardan ROUGE yeniden hesaplama testi ise başarıyla geçmiştir.

### Soru 5 — Future Improvements: V2'de ilk neyi çözerdim?

İlk tercih **H1 — Source Selection V2** olurdu. V1, prompt ve özel tokenlar dahil en fazla 512 token görüyor. İlk kaynak denetiminde 10/10 örnekte fallback kullanıldı; final holdout girdileri 511–512 token düzeyindeydi. Katı temel bulgu kapsamının 0/30 olması, modele doğru kanıtların ulaşıp ulaşmadığını önce incelemeyi anlamlı kılıyor. Bu gözlem kaynağın yetersizliğini kesin kök neden olarak kanıtlamaz; daha iyi bölüm seçiminin başarısını ayrı deneyle ölçmek gerekir.

İlk kontrollü karşılaştırmada V1 ve V2 için aynı 512 token bütçesi, dondurulmuş adapter, tokenizer, Config C ve BF16 hassasiyeti korunur. V2, başlık tanıma ve sonuç odaklı pasaj seçimini iyileştirmeyi hedefler. Her temel bulgunun seçilen girdide bulunup bulunmadığı önceden tanımlanmış kanıtlarla incelenir. Referanslar input seçiminde kullanılmaz. Ölçümler: input bulgu erişilebilirliği, supported/contradicted claim oranı, katı key finding coverage, ROUGE ve kaynak kapsama oranı. Girdi dağılımı değiştiği için yeniden eğitim gerekirse ayrı eşleştirilmiş deney yapılır.

Cuma günkü `future_experiment_plan.md` ile uyumlu öncelikler:

| Öncelik | Hipotez | Gelecekteki deney | Beklenen fayda / doğrulama | Maliyet |
|---:|---|---|---|---|
| 1 | H1: Source selection yetersiz | V1 vs V2, aynı 512 token | Kaynakta bulgu erişimi, factuality, coverage | Orta |
| 2 | H4: Decoding problemi | Yeni development üzerinde tek parametreli ablation | Doğal EOS, daha az kesilme, tekrar ve bilimsel tutarlılık | Düşük–orta |
| 3 | H2: Eğitim verisi yetersiz | 500/1.000/2.000/uygunsa 4.000 örnek; veri kalitesi ve eğitim bütçesi kontrolü | Terminoloji, bilimsel ilişki, coverage | Yüksek |
| 4 | H3: Model kapasitesi sınırlı | FLAN-T5-small vs base; large yalnızca donanım uygunsa | Factuality, çelişki, coverage, VRAM ve gecikme | Yüksek |

Öncelik sırası maliyet ve araştırma değerine dayanan mühendislik önerisidir, doğrulanmış neden sıralaması değildir. V2 geliştirmesi için yeni development ve seçime hiç katılmamış yeni final holdout gerekir; V1 holdout artık bilindiğinden V2 için bağımsız test olarak kullanılamaz. Yeni sayısal release eşikleri V1 holdout sonucuna göre geriye dönük belirlenmez. Bu deneyler bugün uygulanmadı.

## 5. Nihai release kararı

| Karar | Durum |
|---|---|
| Trained successfully | EVET |
| Evaluated successfully | EVET — belgelenen protokol kapsamında |
| Scientifically reliable | KANITLANMADI |
| Research Prototype — Approved for documentation | APPROVED |
| Production Deployment | REJECTED |
| Production-ready | FALSE |
| GitHub commit/push | UNVERIFIED |

Her kullanıcıya gösterilecek özet `requires_review=True` ile dönmelidir. Boş olmayan, erken EOS üreten ve trigram tekrarı olmayan bir özet bile yanlış bilimsel iddia içerebilir. Araştırma prototipi olarak belgeleme onayı, ağırlıkları veya verileri herkese açık paylaşma izni değildir. Temel model Apache 2.0 olarak doğrulanmış; veri seti, adapter ve kaynak içeren dosyaların paylaşım koşulları tam kesinleşmemiştir.

## 6. Sonuç

HealthBrief V1 teknik olarak eğitildi, yeniden yüklendi, bağımsız değerlendirildi ve kayıtlı ortamda 12/12 pytest testini geçti. LoRA'nın ROUGE kazanımı belirgin olsa da kaynak sadakati ve temel bulgu kapsamı yetersiz kaldı. Haftanın temel kazanımı yalnızca model geliştirmek değil, performans artışının sınırlarını ölçmek, hataları şeffaf biçimde belgelemek ve güvenli olmayan gerçek kullanım kararını reddedebilmektir.

**Başarılı fine-tuning ≠ yüksek ROUGE ≠ bilimsel doğruluk ≠ production readiness.**

### Dayanaklar

`day_02_peft_lora_preparation.md`, `day_03_lora_training.md`, `day_04_peft_inference_factuality.md`, `day_05_final_evaluation.md`, `future_experiment_plan.md`, `final_holdout_metrics.csv`, `holdout_bootstrap.csv`, `final_factuality_summary.csv`, `final_error_analysis.csv`, `release_decision.csv`, `inference_smoke_test.csv`, `final_test_results.csv`, `reproducibility_audit.csv` ve 29 Kasım tarihli paylaşılan terminal/notebook çıktıları. Yerel CSV'lerin tamamına doğrudan erişim olmadığı için terminal veya raporda görülmeyen kontroller doğrulanmış sayılmamıştır.
