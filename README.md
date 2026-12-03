# YOLOv8 ve Derin Öğrenme (MobileNetV2) ile Kıyafet Sınıflandırma ve Bütçe Bazlı Kombin Öneri Sistemi

Bu proje, **clothing-dataset** görsel veri setini kullanarak **YOLOv8** ile kıyafet/nesne bölgesi tespiti ve kırpma işlemi yapan, **TensorFlow/Keras (`MobileNetV2`)** tabanlı derin öğrenme modeliyle kıyafet türlerini sınıflandıran ve belirlenen bütçeye göre kombin önerileri oluşturan uçtan uca bir Google Colab uygulamasıdır.

---

## 1. Veri Seti ve Kullanılan Sınıflar

Projede **Alexey Grigorev** tarafından oluşturulan **Clothing Dataset** (`images.csv` ve `images/` klasörü) kullanılmaktadır. Veri setinden öne çıkan 8 ana giyim sınıfı filtrelenmiştir:

* **Üst Giyim:** `T-Shirt`, `Longsleeve`, `Shirt`, `Outwear`
* **Alt Giyim:** `Pants`, `Skirt`
* **Tek Parça:** `Dress`
* **Ayakkabı:** `Shoes`

Veri seti **%70 Eğitim**, **%15 Doğrulama** ve **%15 Test** olacak şekilde ayrılır.

---

## 2. Sistem Mimarisi ve İş Akışı

1. **Veri Hazırlama ve Ön İşleme:** Görseller `160x160` boyutuna getirilir; eğitim setinde yatay çevirme (`RandomFlip`), döndürme (`RandomRotation`) ve yakınlaştırma (`RandomZoom`) uygulanır.
2. **Derin Öğrenme Eğitimi (`MobileNetV2`):** ImageNet ön eğitimli ağırlıklarla `sparse_categorical_crossentropy` kayıp fonksiyonu ve `Adam` optimizasyonu kullanılarak sınıflandırma modeli eğitilir.
3. **Model Değerlendirme ve Görselleştirme:** Test seti üzerinde `loss` ve `accuracy` değerleri ölçülür; eğitim/doğrulama kayıp ve doğruluk eğrileri çizdirilir.
4. **YOLOv8 Bölge Tespiti + CNN Tahmini:** Test örnekleri üzerinde `yolov8n.pt` ile bölge taraması yapılır, uygun kutu kırpılır ve eğitilen CNN modeliyle sınıf tahmini üretilir.
5. **Bütçe Bazlı Kombin Motoru:** Tahmin edilen sınıflara göre belirlenen fiyat aralıklarından ürünler eşleştirilir; `butceye_gore_kombin_oner(katalog_df, maks_butce_tl=...)` fonksiyonu bütçe sınırını aşmayan **Üst Giyim + Alt Giyim + Ayakkabı** kombinini seçip görselleştirir.

---

## 3. Google Colab'da Çalıştırma

Uygulama hücre sırasıyla Google Colab üzerinde çalıştırılmak üzere hazırlanmıştır:

* **Hücre 1:** Paket kurulumları (`ultralytics`, `tensorflow`, `pandas`, `numpy`, `matplotlib`, `pillow`, `opencv-python`) ve veri setinin klonlanması.
* **Hücre 2:** `train_ds`, `val_ds` ve `test_ds` veri hatlarının oluşturulması.
* **Hücre 3:** `MobileNetV2` modelinin derlenmesi ve eğitilmesi.
* **Hücre 4:** Test sonuçlarının yazdırılması ve `Loss` / `Accuracy` grafiklerinin çizilmesi.
* **Hücre 5:** `YOLOv8` + `CNN` ile fiyatlı ürün kataloğunun oluşturulması.
* **Hücre 6:** Maksimum bütçeye göre kombin önerisinin hesaplanması ve görsel olarak sunulması.

---

## 4. Notlar ve Geliştirme Alanları

* İndirim analizine geçmek için `fiyat_araliklari` sözlüğüne orijinal fiyat (`eski_fiyat`), indirimli fiyat (`yeni_fiyat`) ve indirim oranı (`indirim_orani`) sütunları eklenebilir.
* Tek parça `Dress` kombinleri veya indirim oranına göre sıralama kriterleri kombin fonksiyonuna dahil edilebilir.
