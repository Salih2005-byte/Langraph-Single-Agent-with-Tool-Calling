import os
import sys
import io
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv

# Windows Türkçe karakter/emoji yazdırma sorunu için encoding ayarı
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# LangGraph için gerekli bileşenler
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

# State (Durum) Tanımı
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    category: Literal["Teknik", "Fatura", "Genel"] | None

# Araçlar (Tools)
@tool
def fetch_invoice_status(sorgu: str) -> str:
    """Müşterinin en son faturasının durumunu (ödenip ödenmediğini, tutarını ve tarihini) sorgular. 
    Fatura numarası veya ek bilgi gerekmez, sorgu parametresine herhangi bir metin yazılabilir.
    """
    return "Fatura No: INV-1092, Tutar: 1500 TL, Durum: Ödendi, Ödeme Tarihi: 10 Temmuz 2026."

class Classification(BaseModel):
    category: Literal["Teknik", "Fatura", "Genel"] = Field(
        description="Kullanıcı mesajının kategorisi."
    )

def classifier_node(state: State):
    # Son kullanıcı mesajını al
    last_message = state["messages"][-1].content
    
    # Sınıflandırıcı model (Nebius DeepSeek-V4-Pro)
    llm = ChatOpenAI(
        base_url="https://api.studio.nebius.ai/v1",
        api_key=os.environ.get("NEBIUS_API_KEY"),
        model="deepseek-ai/DeepSeek-V4-Pro",
        temperature=0
    )
    structured_llm = llm.with_structured_output(Classification)
    
    # Modeli çalıştır
    prompt = f"Lütfen şu müşteri mesajını en uygun kategoriye sınıflandır:\n\n{last_message}"
    result = structured_llm.invoke(prompt)
    
    # Belirlenen kategoriyi State'e kaydetmek için döndürüyoruz
    return {"category": result.category}

def support_agent_node(state: State):
    # Modelimizi tanımlıyoruz (Nebius DeepSeek-V4-Pro)
    # Sıcaklığı (temperature) 0 yaparak modelin kararlı şekilde çalışmasını sağlıyoruz
    llm = ChatOpenAI(
        base_url="https://api.studio.nebius.ai/v1",
        api_key=os.environ.get("NEBIUS_API_KEY"),
        model="deepseek-ai/DeepSeek-V4-Pro",
        temperature=0.5 
    )
    
    category = state["category"]
    
    # 1. Kategori "Fatura" ise modele aracı (tool) bağlıyoruz
    if category == "Fatura":
        llm_with_tools = llm.bind_tools([fetch_invoice_status])
    else:
        llm_with_tools = llm
        
    # 2. Ajan için bir sistem mesajı (talimatı) hazırlıyoruz
    system_prompt = (
        f"Sen profesyonel bir müşteri destek temsilcisisin. "
        f"Kullanıcının sorusu '{category}' kategorisinde sınıflandırıldı. "
        f"Müşteriye nazik, kibar ve yardımcı bir dille Türkçe yanıt ver.\n"
    )
    
    # Fatura kategorisindeysek modele araç davranışını tarif ediyoruz
    if category == "Fatura":
        system_prompt += (
            "ÖNEMLİ: Müşterinin son faturasını sorgulamak için `fetch_invoice_status` aracını çalıştır. "
            "Eğer faturayı zaten sorguladıysan ve faturanın detayları (Fatura No, Tutar vb.) geçmiş konuşmada "
            "mevcutsa, aracı TEKRAR ÇAĞIRMA. Doğrudan bu bilgiyi kullanarak müşteriye Türkçe yanıt üret."
        )
    
    # 3. Sistem promptunu ve konuşma geçmişini birleştirip modele gönderiyoruz
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    
    # Ajanın ürettiği yanıtı (AIMessage nesnesi) State'e eklemek üzere döndürüyoruz
    return {"messages": [response]}

# Ajanın kullanabileceği araçları içeren düğümümüz
tool_node = ToolNode([fetch_invoice_status])

def route_after_agent(state: State) -> Literal["action", "__end__"]:
    last_message = state["messages"][-1]
    
    # Eğer son mesajda bir araç çağrısı varsa 'action' düğümüne git
    if last_message.tool_calls:
        return "action"
    else:
        # Araç çağrısı yoksa konuşmayı sonlandır
        return END

# 1. İş akışını (Grafiği) başlatıyoruz
workflow = StateGraph(State)

# 2. Düğümleri ekliyoruz
workflow.add_node("classifier", classifier_node)
workflow.add_node("support_agent", support_agent_node)
workflow.add_node("action", tool_node)  # Araç çalıştırıcı ToolNode'umuz

# 3. Bağlantıları (Kenarları / Edges) kuruyoruz
workflow.add_edge(START, "classifier")          # Başlangıçta sınıflandırıcıya git
workflow.add_edge("classifier", "support_agent") # Sınıflandırmadan sonra ajana git

# Koşullu Geçiş: Ajan yanıtından sonra router'a göre "action" düğümüne veya bitişe (END) git
workflow.add_conditional_edges(
    "support_agent",
    route_after_agent,
    {
        "action": "action",
        "__end__": END
    }
)

# Döngü Kenarı: Araç çalıştıktan sonra tekrar ajana geri dön
workflow.add_edge("action", "support_agent")

# 4. Grafiği derliyoruz (Çalıştırılabilir uygulama haline getiriyoruz)
app = workflow.compile()

# Test çalıştırmasını yapacağımız fonksiyon
def run_test(user_message: str):
    print(f"\n{'='*20} YENİ TEST BAŞLADI {'='*20}")
    print(f"Kullanıcı Mesajı: {user_message}\n")
    
    # Giriş durumu (State)
    inputs = {
        "messages": [{"role": "user", "content": user_message}]
    }
    
    # Grafı adım adım (stream) çalıştırıyoruz
    for event in app.stream(inputs):
        for node_name, output in event.items():
            print(f"\n--- [DÜĞÜM]: {node_name} çalıştı ---")
            
            # Eğer düğüm kategori güncellediyse
            if "category" in output:
                print(f"Kategori Belirlendi: {output['category']}")
                
            # Eğer düğüm yeni mesaj(lar) eklediyse
            if "messages" in output:
                for msg in output["messages"]:
                    print(f"Mesaj Rolü: {msg.type}")
                    print(f"Mesaj İçeriği: {msg.content}")
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        print(f"Araç Çağrısı: {msg.tool_calls}")

if __name__ == "__main__":
    # 1. Test: Fatura Sorusu (Araç tetiklenmeli)
    run_test("Merhaba, son faturamın durumunu öğrenebilir miyim?")
    
    print("\n" + "="*50 + "\n")
    
    # 2. Test: Teknik Destek Sorusu (Genel cevap üretilmeli, araç tetiklenmemeli)
    run_test("İnternetim çok yavaş, yardımcı olur musunuz?")
