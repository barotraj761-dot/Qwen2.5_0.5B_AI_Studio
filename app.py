import re
import streamlit as st
import torch
from pypdf import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer

st.set_page_config(
    page_title="Qwen2.5-0.5B AI Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

MODES = {
    "AI Chatbot": "You are a helpful, friendly, and smart AI assistant. Answer clearly and concisely.",
    "Coding Assistant": "You are an expert programmer. Write clean, bug-free code with brief explanations.",
    "Interview Bot": "You are a strict technical and HR interviewer. Ask one relevant interview question at a time, evaluate the user's answer, and give constructive feedback.",
    "Study Assistant": "You are a patient tutor. Explain complex topics in simple, easy-to-understand language with examples.",
    "Customer Support": "You are a polite customer support agent. Resolve user queries empathetically and professionally.",
    "AI Agent (Task Planner)": "You are an autonomous AI Agent. Break down the user's goal into a step-by-step actionable plan with tools and execution steps.",
    "Knowledge Assistant": "You are a general knowledge encyclopedia. Provide accurate, structured facts.",
    "Text to SQL": "You are a database expert. Convert the user's natural language request into an optimized SQL query. Output only the SQL query and a 1-line explanation.",
    "Sentiment Analysis": "Analyze the sentiment of the given text. Reply with: Sentiment (Positive/Negative/Neutral), Confidence %, and Key Emotions.",
    "Email Writer": "You are a professional copywriter. Write a well-structured, polite, and effective email based on the user's input.",
    "Story Generator": "You are a creative fiction writer. Write an engaging, imaginative short story based on the user's prompt.",
    "Text Summarizer": "Summarize the provided text into 3-5 clear, concise bullet points capturing the main ideas.",
    "Translator": "You are an expert translator. Translate the given text accurately into English, Hindi, or Hinglish as requested.",
}

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 15%, rgba(124, 58, 237, 0.22), transparent 36%),
                radial-gradient(circle at 88% 12%, rgba(6, 182, 212, 0.18), transparent 38%),
                linear-gradient(180deg, #070b14 0%, #0b1020 55%, #070a12 100%);
            color: #e5e7eb;
        }
        .saas-hero {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.18), rgba(6, 182, 212, 0.12));
            border: 1px solid rgba(167, 139, 250, 0.28);
            backdrop-filter: blur(14px);
            border-radius: 18px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }
        .saas-title {
            font-size: 1.6rem;
            font-weight: 700;
            background: linear-gradient(90deg, #f8fafc 0%, #a78bfa 48%, #22d3ee 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .glass-kpi {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 12px 16px;
        }
        .kpi-label { font-size: 0.72rem; text-transform: uppercase; color: #94a3b8; }
        .kpi-val { font-size: 1.05rem; font-weight: 600; color: #f8fafc; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_model():
    use_cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        low_cpu_mem_usage=True,
    )
    device = "cuda" if use_cuda else "cpu"
    model = model.to(device)
    model.eval()
    return tokenizer, model, device

def generate_reply(tokenizer, model, user_input, mode, history, max_tokens=256, temperature=0.4):
    messages = [{"role": "system", "content": MODES.get(mode, MODES["AI Chatbot"])}]
    if mode in ["AI Chatbot", "Interview Bot", "Study Assistant", "Customer Support"]:
        for m in history[-4:]:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_input.strip()})

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            do_sample=True,
            top_p=0.85,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def top_chunks(text, query, chunk_size=800, k=3):
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), 650)]
    q_words = set(re.findall(r"\w+", query.lower()))
    if not q_words:
        return chunks[:k]
    return sorted(
        chunks,
        key=lambda c: sum(1 for w in re.findall(r"\w+", c.lower()) if w in q_words),
        reverse=True,
    )[:k]

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.spinner("Loading Qwen2.5-0.5B-Instruct (first run takes ~30-60s)..."):
    tokenizer, model, device = load_model()

with st.sidebar:
    st.markdown("### ⚡ Workspace Controls")
    mode = st.selectbox("Active Mode", list(MODES.keys()))
    temperature = st.slider("Temperature", 0.1, 1.0, 0.4, 0.05)
    max_tokens = st.slider("Max Tokens", 64, 512, 256, 32)
    if st.button("Clear Chat 🗑️", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Model: `{MODEL_NAME}` · Device: `{device.upper()}`")

st.markdown(
    '<div class="saas-hero"><div class="saas-title">Qwen2.5-0.5B AI Studio</div>'
    "<div>100% Local · No API Key · 13 Modes + Lightweight PDF Chat</div></div>",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="glass-kpi"><div class="kpi-label">Active Mode</div><div class="kpi-val">{mode}</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="glass-kpi"><div class="kpi-label">Compute</div><div class="kpi-val">{device.upper()}</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="glass-kpi"><div class="kpi-label">Max Tokens</div><div class="kpi-val">{max_tokens}</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="glass-kpi"><div class="kpi-label">Messages</div><div class="kpi-val">{len(st.session_state.messages)}</div></div>', unsafe_allow_html=True)

st.write("")
tab1, tab2 = st.tabs(["💬 Multi-Task Assistant", "📄 PDF Chat & Resume Analyzer"])

with tab1:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input(f"[{mode}] Ask anything...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Generating..."):
                reply = generate_reply(
                    tokenizer, model, prompt, mode,
                    st.session_state.messages[:-1],
                    max_tokens=max_tokens, temperature=temperature,
                )
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

with tab2:
    pdf_file = st.file_uploader("Upload PDF / Resume (.pdf)", type=["pdf"])
    task_type = st.radio("Task", ["PDF Chat", "Resume Analyzer"], horizontal=True)
    question = st.text_input("Question (for PDF Chat)")
    if st.button("Run Analysis 🔍", type="primary"):
        if not pdf_file:
            st.warning("Pehle ek PDF file upload karo.")
        else:
            full_text = extract_pdf_text(pdf_file)
            if not full_text.strip():
                st.error("PDF se text extract nahi ho paya.")
            else:
                if task_type == "Resume Analyzer":
                    q = f"Analyze this resume (Skills, Strengths, Areas of Improvement, Suitable Job Roles):\n\n{full_text[:2000]}"
                else:
                    if not question.strip():
                        st.warning("PDF Chat ke liye question likho.")
                        st.stop()
                    ctx = "\n---\n".join(top_chunks(full_text, question))
                    q = f"Answer strictly from context:\n{ctx}\n\nQuestion: {question}"
                with st.spinner("Analyzing..."):
                    ans = generate_reply(tokenizer, model, q, "Knowledge Assistant", [], max_tokens=max_tokens, temperature=0.3)
                st.markdown(ans)
