import os
import pandas as pd
import sqlite3

CSV_FILE = "Sample - Superstore.csv"
DB_FILE = "fatura_sistemi.db"

def build_database():
    if not os.path.exists(CSV_FILE):
        print(f"Hata: {CSV_FILE} bulunamadı.")
        return

    print(f"Sample - Superstore.csv okunuyor ve 3 iliskisel tabloya donusturuluyor...")
    
    # Try reading with windows-1252 or latin1 encoding
    try:
        df = pd.read_csv(CSV_FILE, encoding="windows-1252")
    except Exception:
        df = pd.read_csv(CSV_FILE, encoding="latin1")

    # 1. SEKTOR Tablosu (Category sütunundan)
    unique_categories = sorted(df['Category'].unique())
    sektor_df = pd.DataFrame({
        'sektor_id': range(1, len(unique_categories) + 1),
        'sektor_adi': unique_categories
    })

    # 2. KISILER Tablosu (Customer Name sütunundan)
    unique_customers = sorted(df['Customer Name'].unique())
    kisiler_df = pd.DataFrame({
        'kisi_id': range(1, len(unique_customers) + 1),
        'ad_soyad': unique_customers
    })

    # 3. ID Mappings (JOIN ilişkileri için)
    category_to_id = dict(zip(sektor_df['sektor_adi'], sektor_df['sektor_id']))
    customer_to_id = dict(zip(kisiler_df['ad_soyad'], kisiler_df['kisi_id']))

    df['sektor_id'] = df['Category'].map(category_to_id)
    df['kisi_id'] = df['Customer Name'].map(customer_to_id)

    # 4. FATURA Tablosu
    fatura_df = df[['kisi_id', 'sektor_id', 'Sales', 'Order Date']].copy()
    fatura_df.columns = ['kisi_id', 'sektor_id', 'tutar', 'tarih']
    fatura_df['fatura_id'] = range(101, 101 + len(fatura_df))

    # SQLite Veritabanına Yükleme
    conn = sqlite3.connect(DB_FILE)
    kisiler_df.to_sql("kisiler", conn, if_exists="replace", index=False)
    sektor_df.to_sql("sektor", conn, if_exists="replace", index=False)
    fatura_df.to_sql("fatura", conn, if_exists="replace", index=False)
    conn.close()

    print(f"Basarili! {len(kisiler_df)} musteri, {len(sektor_df)} sektor ve {len(fatura_df)} fatura kaydi '{DB_FILE}' veritabanina aktarildi!")

if __name__ == "__main__":
    build_database()
