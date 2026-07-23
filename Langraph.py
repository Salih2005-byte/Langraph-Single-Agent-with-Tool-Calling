import os
import sys
import io
import sqlite3
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv

# Windows Türkçe karakter/emoji yazdırma sorunu için encoding ayarı
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# LangGraph bileşenleri
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# LangChain ve OpenAI bileşenleri
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langgraph.prebuilt import ToolNode

# .env dosyasındaki API anahtarını yükleyelim
load_dotenv()

DB_FILE = "fatura_sistemi.db"

# ==========================================
# İLİŞKİSEL VERİTABANI TOOL (3-Tablo JOIN)
# ==========================================
@tool
def search_invoices_db(kisi_adi: str = None, sektor_adi: str = None) -> str:
    """İlişkisel veritabanından müşteri adına ve/veya harcama sektörüne (kategorisine) göre faturaları sorgular.
    
    Args:
        kisi_adi: Müşterinin adı veya soyadı (Örn: 'Claire', 'Brosina', 'Ahmet')
        sektor_adi: Harcama kategorisi / sektörü (Örn: 'Furniture', 'Office Supplies', 'Technology')
    """
    if not os.path.exists(DB_FILE):
        return "Hata: Veritabanı dosyası (fatura_sistemi.db) bulunamadı. Lütfen önce import_csv_to_db.py dosyasını çalıştırın."

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    # kisiler, sektor ve fatura tablolarını birleştiren SQL JOIN sorgusu
    query = """
        SELECT f.fatura_id, k.ad_soyad, s.sektor_adi, f.tutar, f.tarih
        FROM fatura f
        JOIN kisiler k ON f.kisi_id = k.kisi_id
        JOIN sektor s ON f.sektor_id = s.sektor_id
        WHERE 1=1
    """
    params = []
    
    if kisi_adi:
        query += " AND LOWER(k.ad_soyad) LIKE LOWER(?)"
        params.append(f"%{kisi_adi}%")
        
    if sektor_adi:
        query += " AND LOWER(s.sektor_adi) LIKE LOWER(?)"
        params.append(f"%{sektor_adi}%")
        
    query += " LIMIT 10"  # En fazla 10 kayıt getir
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        return f"Belirtilen kriterlere (Kişi: {kisi_adi or 'Tümü'}, Sektör: {sektor_adi or 'Tümü'}) uygun fatura kaydı bulunamadı."
        
    result_lines = []
    for row in rows:
        f_id, ad_soyad, sektor, tutar, tarih = row
        result_lines.append(f"Fatura ID: #{f_id} | Müşteri: {ad_soyad} | Kategori: {sektor} | Tutar: ${tutar:.2f} | Tarih: {tarih}")
        
    return "\n".join(result_lines)


# ==========================================
# STATE (DURUM) VE MODEL YAPILANDIRMASI
# ==========================================
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    category: Literal["Teknik", "Fatura", "Genel"] | None

class Classification(BaseModel):
    category: Literal["Teknik", "Fatura", "Genel"] = Field(
        description="Kullanıcı mesajının kategorisi."
    )

def classifier_node(state: State):
    last_message = state["messages"][-1].content
    
    llm = ChatOpenAI(
        base_url="https://api.studio.nebius.ai/v1",
        api_key=os.environ.get("NEBIUS_API_KEY"),
        model="deepseek-ai/DeepSeek-V4-Pro",
        temperature=0
    )
    structured_llm = llm.with_structured_output(Classification)
    prompt = f"Lütfen şu müşteri mesajını en uygun kategoriye sınıflandır:\n\n{last_message}"
    result = structured_llm.invoke(prompt)
    
    return {"category": result.category}

def support_agent_node(state: State):
    llm = ChatOpenAI(
        base_url="https://api.studio.nebius.ai/v1",
        api_key=os.environ.get("NEBIUS_API_KEY"),
        model="deepseek-ai/DeepSeek-V4-Pro",
        temperature=0.3
    )
    
    category = state["category"]
    
    if category == "Fatura":
        llm_with_tools = llm.bind_tools([search_invoices_db])
    else:
        llm_with_tools = llm
        
    system_prompt = (
        f"Sen profesyonel bir müşteri destek temsilcisisin. "
        f"Kullanıcının sorusu '{category}' kategorisinde sınıflandırıldı. "
        f"Müşteriye nazik ve yardımcı bir dille Türkçe yanıt ver.\n"
    )
    
    if category == "Fatura":
        system_prompt += (
            "ÖNEMLİ: Müşterinin veya belirli bir kategorideki fatura detaylarını öğrenmek için `search_invoices_db` aracını kullan. "
            "Kullanıcı mesajından kişi adını (kisi_adi) ve/veya harcama kategorisini (sektor_adi: örn. Furniture, Office Supplies, Technology) tespit edip araca ilet. "
            "Veritabanından gelen yanıtı müşteriye anlaşılır bir biçimde sun."
        )
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    
    return {"messages": [response]}

tool_node = ToolNode([search_invoices_db])

def route_after_agent(state: State) -> Literal["action", "__end__"]:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "action"
    return END

# ==========================================
# LANGGRAPH AKIŞ KURULUMU
# ==========================================
workflow = StateGraph(State)

workflow.add_node("classifier", classifier_node)
workflow.add_node("support_agent", support_agent_node)
workflow.add_node("action", tool_node)

workflow.add_edge(START, "classifier")
workflow.add_edge("classifier", "support_agent")

workflow.add_conditional_edges(
    "support_agent",
    route_after_agent,
    {
        "action": "action",
        "__end__": END
    }
)

workflow.add_edge("action", "support_agent")

app = workflow.compile()

# Test çalıştırma fonksiyonu
def run_test(user_message: str):
    print(f"\n{'='*20} YENİ TEST BAŞLADI {'='*20}")
    print(f"Kullanıcı Mesajı: {user_message}\n")
    
    inputs = {"messages": [{"role": "user", "content": user_message}]}
    
    for event in app.stream(inputs):
        for node_name, output in event.items():
            print(f"\n--- [DÜĞÜM]: {node_name} çalıştı ---")
            if "category" in output:
                print(f"Kategori Belirlendi: {output['category']}")
            if "messages" in output:
                for msg in output["messages"]:
                    print(f"Mesaj Rolü: {msg.type}")
                    print(f"Mesaj İçeriği: {msg.content}")

if __name__ == "__main__":
    run_test("Claire Gute kişisinin Furniture kategorisindeki faturalarını getirebilir misin?")
