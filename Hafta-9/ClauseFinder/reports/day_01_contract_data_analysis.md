# ClauseFinder — Gün 1: Contract Data Analysis

**Tarih:** 7 Aralık 2026 | **Hafta:** 9 | **Ana konu:** RAG

## 1. Projenin amacı

ClauseFinder, Türkçe sözleşmelerde kullanıcı sorularına ilişkin maddeleri bulan ve kaynaklara dayalı cevaplar üreten bir RAG uygulaması olarak tasarlanmaktadır. Yeterli kanıt olmadığında sistemin kesin cevap vermemesi hedeflenmektedir. Proje hukuki danışmanlık amacı taşımaz. İlk gün veri hazırlama ve değerlendirme altyapısı oluşturuldu.

## 2. RAG nedir?

Retrieval Augmented Generation (RAG), bir LLM'in cevap üretmeden önce harici bilgi kaynaklarından ilgili metinleri getirmesini sağlayan yaklaşımdır. Retriever ilgili belgeleri bulur, Generator ise bu belgeleri kullanarak cevap üretir. Fine-tuning'den farklı olarak bu projede model ağırlıkları güncellenmeyecek; bilgi, arama yoluyla modele sağlanacaktır.

## 3. Kullanılan Türkçe veri seti

Kaynak: [newmindai/contract-retrieval](https://huggingface.co/datasets/newmindai/contract-retrieval). Veri setinin yayımlanan lisans beyanı Apache-2.0'dır; çalışma anındaki lisans ve revision çıktısı paylaşılan notebook sonuçlarından ayrıca doğrulanamadı. Üç configuration'ın tamamı kullanıldı, örnekleme yapılmadı.

| Configuration | Kayıt | Orijinal sütun sayısı |
|---|---:|---:|
| corpus | 272 | 4 |
| queries | 272 | 3 |
| default (Qrels) | 272 | 3 |

Yayımlanan split adı `train` olmakla birlikte model eğitimi yapılmamaktadır.

## 4. Corpus, Queries ve Qrels ilişkisi

Corpus aranacak sözleşme parçalarını, Queries kullanıcı sorularını, Qrels ise soru ile referans kaynak arasındaki ilgililik ilişkisini içerir. `query-id` ve `corpus-id` üzerinden tablolar birleştirildi. Qrels yalnızca değerlendirme için kullanılacak, arama indeksine eklenmeyecektir.

## 5. Veri kalitesi sonuçları

| Kontrol | Sonuç |
|---|---:|
| Eksik değer (üç tablo) | 0 |
| Boş corpus metni / boş soru | 0 / 0 |
| Tekrarlanan corpus ID / query ID | 0 / 0 |
| Tekrarlanan corpus metni | 0 |
| Tekrarlanan soru metni (ilk kayıt hariç) | 2 |
| Geçersiz soru / corpus referansı | 0 / 0 |
| Geçersiz relevance etiketi | 0 |

272 Qrels kaydının tamamı `score=1` değerine sahiptir. İki tekrar grubunda aynı soru metni farklı kaynaklara bağlanmaktadır; kayıtlar silinmedi. `title` alanı tek benzersiz değer içeriyor ve görüntüde boş görünüyor. Null kontrolü boş string değerlerini yakalamaz.

## 6. Sözleşme türleri ve metin uzunlukları

| Sözleşme türü | Corpus parçası | Oran |
|---|---:|---:|
| Hasılat Paylaşım | 157 | %57,72 |
| Enerji Satış | 63 | %23,16 |
| Banka Hesap Rehni | 52 | %19,12 |

| İstatistik | Corpus karakter | Corpus kelime | Query karakter | Query kelime |
|---|---:|---:|---:|---:|
| Min | 29 | 3 | 22 | 4 |
| Max | 2557 | 319 | 121 | 15 |
| Mean | 421,34 | 53,19 | 58,38 | 7,54 |
| Median | 337,50 | 43,50 | 56 | 7 |
| Std | 312,73 | 39,88 | 18,24 | 2,29 |
| P95 | 1017,70 | 129,25 | 93,45 | 12 |

Corpus uzunluk dağılımı sağa çarpıktır. En uzun üç parça 319, 218 ve 212 kelimedir. Veri zaten çoğunlukla kısa pasajlardan oluşmaktadır. Kelime sayısı token sayısı değildir; uygun chunk boyutu henüz belirlenmedi.

## 7. Ground Truth ve referans kanıt analizi

Ground Truth tablosu 272 satır ve 6 sütundan oluşur. 272 benzersiz soru ve 272 benzersiz corpus ID'si bulunur; eksik değer yoktur. Mevcut etiketler bire bir eşleşmektedir, fakat başka ilgili kaynakların bulunmadığı anlamına gelmez.

Seed 42 ile seçilen beş soru-kaynak eşleşmesi birlikte manuel olarak incelendi.

| Örnek | Soru konusu | Answerability |
|---|---|---|
| 1 | Ek protokollerin yürürlüğe girmesi | YES |
| 2 | Uyuşmazlıkların çözüm yeri | YES |
| 3 | Teminat temsilcisinin yetkileri | PARTIAL |
| 4 | Görevli şirketin harcamaları | YES |
| 5 | Çalışanların üçüncü kişilere verdiği zararlar | NO |

Beş örneğin tamamında soru ve kaynak ilgili bulundu; corpus kimlikleri belirlenebildi. Üç örnek tamamen (%60), bir örnek kısmen (%20) cevaplanabilir; bir örnek (%20) cevaplanamaz. Üçüncü örnekte yetkiler tek tek belirtilmemiş, beşinci örnekte sorumlu taraf açıkça yazılmamıştır. Bu sonuçlar yalnızca beş örneğe ait referans kalitesi incelemesidir, model performansı değildir.

Retrieval Corpus (272 × 3), Query Inputs (272 × 2) ve Evaluation Targets (272 × 3) birbirinden ayrıldı. Qrels ve soru metinleri belge arama indeksine eklenmeyecektir.

## 8. Veri ayrım stratejisi

`docName` üç sözleşme türünü göstermektedir; benzersiz sözleşme kimliği olduğu doğrulanamadığından Contract Type-Based Split seçildi.

| Split | Sözleşme türü | Soru | Oran |
|---|---|---:|---:|
| Development | Hasılat Paylaşım | 157 | %57,72 |
| Validation | Enerji Satış | 63 | %23,16 |
| Final Test | Banka Hesap Rehni | 52 | %19,12 |

Split manifesti 272 × 4 boyutundadır. Beş bütünlük kontrolü başarılıdır: üç query ID kesişimi, kaynak grup kesişimi ve eksik soru sayısı sıfırdır. Tekrarlanan soru metinleri kendi gruplarında kalmıştır. Sabit grup ataması deterministiktir; seed sonucu değiştirmez. 272 corpus parçasının tamamı aranabilir bilgi tabanında kalacaktır.

Daha önce manuel incelenen iki final test eşleşmesi (`6917a8679cfc188fb24d1132`, `6917a80a9cfc188fb24d110d`) manifestte korunacak, final ölçümünden hariç tutulacaktır. Planlanan final ölçüm kapsamı 50 sorudur. Veri kalite incelemesinde ayrıca bazı final soru metinleri görülmüştür; bu nedenle kalan grubun bütünüyle kör/hiç görülmemiş olduğu iddia edilemez. Final etiketleri konfigürasyon seçiminde kullanılmamalıdır.

## 9. Otomatik test sonuçları

| Test | Sonuç |
|---|---|
| Corpus Integrity Test | PASS |
| Query Integrity Test | PASS |
| Qrels Integrity Test | PASS |
| Ground Truth Mapping Test | PASS |
| Split Leakage Test | PASS |

Toplam 5 testin 5'i başarılıdır (%100), başarısız test yoktur. Bu sonuç veri hazırlama kontrollerine aittir; retrieval veya cevap doğruluğunu ölçmez.

## 10. Teknik öğrenimler ve sınırlamalar

Corpus, Queries ve Qrels ilişkisi, referans bütünlüğü, ground truth oluşturma, grup bazlı ayrım ve tekrarlanabilir değerlendirme öğrenildi. İlgili kaynak bulmak, soruyu cevaplayabilmekle aynı şey değildir. Veri setinde doğrulanmış tam sözleşme kimlikleri ve hazır cevap aralıkları yoktur; mevcut corpus ID kaynak parçasını tanımlar. Tek sözleşme türüne dayalı split'ler zorluk farklarından etkilenebilir. Semantik sızıntının tamamen engellendiği kanıtlanmamıştır.

Notebook çıktıları, grafikler, analiz tabloları ve test sonuçları incelendi; yerel CSV dosyalarının fiziksel olarak kaydedildiği ayrıca doğrulanmadı. Henüz chunking, embedding, Vector Store, retrieval veya cevap üretimi yapılmadı. İlk günün veri hazırlama hedefleri tamamlandı.
