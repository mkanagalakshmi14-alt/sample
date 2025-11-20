import requests
import streamlit as st
import pandas as pd
import os
import json
from datetime import datetime
from dotenv import load_dotenv
import httpx
import urllib3

# -------------------- LangChain imports --------------------
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
# from langchain.embeddings.openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
# from langchain.chat_models import ChatOpenAI
from langchain.chains import create_retrieval_chain

# -------------------- ENV SETUP --------------------
load_dotenv()
CUSTOM_API_KEY = os.getenv("CUSTOM_API_KEY")
CUSTOM_API_BASE = os.getenv("CUSTOM_API_BASE", "https://genailab.tcs.in")

if not CUSTOM_API_KEY:
    st.error("❌ Please set CUSTOM_API_KEY in your .env file.")
    st.stop()

# -------------------- DISABLE SSL WARNINGS --------------------
requests.packages.urllib3.disable_warnings()
session = requests.Session()
session.verify = False
requests.get = session.get
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# -------------------- LLM & Embeddings --------------------
client = httpx.Client(verify=False)

llm = ChatOpenAI(
    base_url=CUSTOM_API_BASE,
    model="azure_ai/genailab-maas-DeepSeek-V3-0324",
    api_key=CUSTOM_API_KEY,
    http_client=client,
    temperature=0.4,
)

embedding_model = OpenAIEmbeddings(
    base_url=CUSTOM_API_BASE,
    model="azure/genailab-maas-text-embedding-3-large",
    api_key=CUSTOM_API_KEY,
    http_client=client,
)

# -------------------- CONSTANTS --------------------
POLICY_CSV_PATH = "policy_data.csv"
CHAT_JSON_PATH = "chat_history.json"
VECTORSTORE_PATH = "policy_vectorstore"
ADMIN_EMAIL = "admin@policy.com"
USER_EMAIL = "user@policy.com"

# -------------------- UTILITIES --------------------
def read_policy_data():
    if os.path.exists(POLICY_CSV_PATH):
        return pd.read_csv(POLICY_CSV_PATH)
    return pd.DataFrame()

def save_chat_history():
    with open(CHAT_JSON_PATH, "w") as f:
        json.dump(st.session_state.chat_history, f, indent=2)

def ingest_policy_csv(csv_path):
    df = pd.read_csv(csv_path)
    docs = []
    for _, row in df.iterrows():
        content = row.to_string()
        doc = Document(page_content=content, metadata=row.to_dict())
        docs.append(doc)
    if docs:
        if not os.path.exists(VECTORSTORE_PATH):
            os.makedirs(VECTORSTORE_PATH)
        vectorstore = FAISS.from_documents(docs, embedding_model)
        vectorstore.save_local(VECTORSTORE_PATH)
        return vectorstore
    return None

def load_vectorstore():
    if os.path.exists(f"{VECTORSTORE_PATH}/index.faiss"):
        return FAISS.load_local(VECTORSTORE_PATH, embedding_model, allow_dangerous_deserialization=True)
    return None

# -------------------- CHAT LOGIC --------------------
def chat_response_rag(user_input):
    if "vectorstore" not in st.session_state or st.session_state.vectorstore is None:
        return "⚠️ No policy data available. Please ask admin to upload CSV first."

    retriever = st.session_state.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # rag_chain = create_retrieval_chain.from_chain_type(
    #     llm=llm,
    #     chain_type="stuff",
    #     retriever=retriever,
    #     return_source_documents=True
    # )
    rag_chain = create_retrieval_chain(
    retriever=retriever,
    llm=ChatOpenAI(
        model="gpt-4o-mini",
        api_key=CUSTOM_API_KEY,
        )
    )


    try:
        # result = rag_chain({"query": user_input})
        result = rag_chain.invoke({"input": user_input})
        # answer = result["result"]
        answer = result["answer"]
        # sources = result.get("source_documents", [])
        sources = result.get("context", [])
        if sources:
            answer += "\n\n**Source Policies:**\n"
            for i, doc in enumerate(sources, 1):
                answer += f"\n{i}. {doc.page_content[:300]}..."
        return answer
    except Exception as e:
        return f"❌ Chat Error: {e}"

# -------------------- STREAMLIT SETUP --------------------
st.set_page_config(page_title="🛡️ Policy Recommendation Assistant", page_icon="📄", layout="wide")

# -------------------- SESSION STATE --------------------
if "page" not in st.session_state:
    st.session_state.page = "login"

if "chat_history" not in st.session_state:
    if os.path.exists(CHAT_JSON_PATH):
        with open(CHAT_JSON_PATH, "r") as f:
            st.session_state.chat_history = json.load(f)
    else:
        st.session_state.chat_history = []

if "policy_df" not in st.session_state:
    st.session_state.policy_df = read_policy_data()

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_vectorstore()

# -------------------- LOGIN PAGE --------------------
if st.session_state.page == "login":
    st.title("🔐 Policy Recommendation Assistant - Login")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if email == ADMIN_EMAIL and password == "admin123":
            st.session_state.page = "admin"
            st.rerun()
        elif email == USER_EMAIL and password == "user123":
            st.session_state.page = "user"
            st.rerun()
        else:
            st.error("❌ Invalid credentials")

# -------------------- ADMIN PAGE --------------------
elif st.session_state.page == "admin":
    st.sidebar.title("⚙️ Admin Panel")
    if st.sidebar.button("Logout"):
        st.session_state.page = "login"
        st.rerun()

    st.title("📄 Policy Management (CSV Upload)")
    uploaded_file = st.file_uploader("📤 Upload Policy CSV", type=["csv"])

    if uploaded_file:
        with open(POLICY_CSV_PATH, "wb") as f:
            f.write(uploaded_file.read())
        st.session_state.policy_df = read_policy_data()
        st.session_state.vectorstore = ingest_policy_csv(POLICY_CSV_PATH)
        st.success(f"✅ CSV uploaded & vectorstore created! Total rows: {len(st.session_state.policy_df)}")

    if not st.session_state.policy_df.empty:
        st.subheader("📊 Current Policy Data")
        st.dataframe(st.session_state.policy_df, use_container_width=True)
    else:
        st.warning("⚠️ No policy data available.")

# -------------------- USER PAGE --------------------
elif st.session_state.page == "user":
    st.sidebar.title("👥 User Panel")
    if st.sidebar.button("Logout"):
        st.session_state.page = "login"
        st.session_state.chat_history = []
        save_chat_history()
        st.rerun()

    st.title("💬 Chat with Policy Recommendation Assistant")

    # Display chat history
    for msg in st.session_state.chat_history:
        st.chat_message(msg["role"]).write(f"[{msg['timestamp']}] {msg['content']}")

    # Input for new user query
    query = st.chat_input("Describe your insurance needs…")

    if query:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Add user message
        user_msg = {"role": "user", "content": query, "timestamp": timestamp}
        st.session_state.chat_history.append(user_msg)
        st.chat_message("user").write(f"[{timestamp}] {query}")

        # Generate assistant response using RAG
        reply = chat_response_rag(query)
        timestamp_reply = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        assistant_msg = {"role": "assistant", "content": reply, "timestamp": timestamp_reply}
        st.session_state.chat_history.append(assistant_msg)
        st.chat_message("assistant").write(f"[{timestamp_reply}] {reply}")

        # Save chat history
        save_chat_history()
