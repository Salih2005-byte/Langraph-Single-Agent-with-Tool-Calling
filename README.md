# LangGraph - İlişkisel Veritabanı (RDBMS) Destekli Müşteri Destek Asistanı

Bu proje, LangGraph'ın **Durum (State)**, **Düğümler (Nodes)**, **Kenarlar (Edges)** ve **İlişkisel Veritabanı Destekli Araç Kullanımı (Tool Calling)** döngüsünü uygulayan gelişmiş bir müşteri destek asistanıdır.

Proje, **Nebius AI Studio** üzerinde barındırılan **DeepSeek-V4-Pro** modelini ve **SQLite** ilişkisel veritabanını kullanır.

---

## 🏗️ Proje İşleyişi ve Veritabanı Mimarisi

### 1. İlişkisel Veritabanı Şeması (3-Tablo Yapısı)
Sistem, verileri tek parçada tutmak yerine normalizasyon prensiplerine uygun olarak 3 ilişkisel tabloda saklar (`fatura_sistemi.db`):
- **`kisiler` (Referans Tablosu):** Müşteri bilgilerini tutar (`kisi_id`, `ad_soyad`).
- **`sektor` (Referans Tablosu):** Harcama kategorilerini tutar (`sektor_id`, `sektor_adi`: *Furniture*, *Office Supplies*, *Technology*).
- **`fatura` (Olay / Köprü Tablosu):** Harcama tutarı ve tarihlerini tutar. `kisi_id` ve `sektor_id` yabancı anahtarları (FK) ile diğer iki tabloya bağlanır.

```
[kisiler] (1) <--- (N) [fatura] (N) ---> (1) [sektor]
```

### 2. LangGraph Akış Adımları
1. **Sınıflandırıcı (ClassifierNode):** Kullanıcı mesajını okur ve mesajı `"Teknik"`, `"Fatura"` veya `"Genel"` kategorilerine sınıflandırır.
2. **Destek Ajanı (SupportAgentNode):** 
   - Kategori `"Fatura"` ise, veritabanına 3'lü **SQL JOIN** sorgusu atan `search_invoices_db` aracını bağlar.
   - Kategori `"Teknik"` veya `"Genel"` ise genel yanıt üretir.
3. **Yönlendirici (Router - route_after_agent):** Ajan araç çağırmak istiyorsa `action` düğümüne yönlendirir; yanıt tamamlandıysa akışı bitirir (`END`).
4. **Araç Çalıştırıcı (ActionNode):** Modelin parametrelerini (`kisi_adi`, `sektor_adi`) alarak veritabanında dinamik SQL JOIN çalıştırır ve sonucu ajana sunar.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone <repo-url>
cd Langraph-Single-Agent-with-Tool-Calling
```

### 2. Sanal Ortamı Aktif Edin
```powershell
# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
pip install pandas "langgraph-cli[inmem]"
```

### 4. API Anahtarını Tanımlayın
`.env` dosyasında Nebius API anahtarınızı tanımlayın:
```env
NEBIUS_API_KEY=nba-buraya_kendi_anahtarinizi_yazin
```

### 5. Veritabanını Oluşturun ve Verileri Yükleyin
`Sample - Superstore.csv` verilerini SQLite veritabanına dönüştürmek için:
```bash
python import_csv_to_db.py
```
*(793 müşteri, 3 sektör ve 9.994 fatura kaydı otomatik yüklenir).*

### 6. Test Çalıştırması Yapın
```bash
python Langraph.py
```

## 🛠️ Kullanılan Teknolojiler
- **LangGraph & LangChain:** Ajan akış kontrolü ve tool yönetimi.
- **SQLite3 & Pandas:** İlişkisel veritabanı sorgulama ve CSV veri dönüştürme.
- **Nebius AI Studio:** LLM sağlayıcısı (Model: `deepseek-ai/DeepSeek-V4-Pro`).
- **Pydantic:** Yapılandırılmış çıktı şemaları.
