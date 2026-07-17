# LangGraph - Müşteri Desteği Sınıflandırıcı ve Yanıtlayıcı (Single Agent with Tool Calling)

Bu proje, LangGraph'ın en temel yapı taşları olan **Durum (State)**, **Düğümler (Nodes)**, **Kenarlar (Edges)** ve **Araç Kullanımı (Tool Calling)** döngüsünü anlamak için tasarlanmış tek ajanlı bir müşteri destek asistanı uygulamasıdır.

Proje, **Nebius AI Studio** üzerinde barındırılan gelişmiş **DeepSeek-V4-Pro** modelini kullanarak çalışır.

---

## Proje İşleyişi (Mimari)

Sistem aşağıdaki adımları sırayla izler:
1. **Sınıflandırıcı (ClassifierNode):** Gelen kullanıcı mesajını okur ve Pydantic şeması kullanarak mesajı `"Teknik"`, `"Fatura"` veya `"Genel"` kategorilerinden birine kesin olarak sınıflandırır.
2. **Destek Ajanı (SupportAgentNode):** 
   - Kategori `"Fatura"` ise, modele fatura detaylarını sorgulayabileceği `fetch_invoice_status` aracını (tool) bağlar.
   - Kategori `"Teknik"` veya `"Genel"` ise, araç bağlamadan düz bir şekilde kullanıcıya yanıt üretir.
3. **Yönlendirici (Router - route_after_agent):** Ajanın son ürettiği çıktıya bakar. Eğer bir araç çağırma isteği (`tool_calls`) varsa akışı `action` düğümüne yönlendirir; araç çağrısı yoksa akışı sonlandırır (`END`).
4. **Araç Çalıştırıcı (ActionNode):** Modelin çağrdığı fonksiyonu (aracı) çalıştırır ve dönen yanıtı (`ToolMessage`) durum geçmişine ekleyerek akışı tekrar ajana döndürür (Döngü).

---

## Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone <repo-url>
cd Langraph-Single-Agent-with-Tool-Calling
```

### 2. Sanal Ortam Oluşturun ve Aktif Edin
**Windows için:**
```powershell
python -m venv .venv
.venv\Scripts\activate
```
**macOS/Linux için:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 4. API Anahtarını Tanımlayın
Projenin kök dizininde bir `.env` dosyası oluşturun (veya `.env.example` dosyasının adını `.env` yapın) ve Nebius API anahtarınızı girin:
```env
NEBIUS_API_KEY=nba-buraya_kendi_anahtarinizi_yazin
```

### 5. Çalıştırın ve Test Edin
```bash
python Langraph.py
```

---

## Kullanılan Teknolojiler
- **LangGraph:** Ajan tabanlı akış kontrolü ve durum yönetimi.
- **LangChain:** Model entegrasyonu, araç (tool) dekoratörleri ve mesaj şemaları.
- **Nebius AI Studio:** LLM sağlayıcısı (Model: `deepseek-ai/DeepSeek-V4-Pro`).
- **Pydantic:** Yapılandırılmış çıktılar (Structured Outputs) için veri doğrulama.
