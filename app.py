import re
import requests
import streamlit as st
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pypdf import PdfReader

st.set_page_config(
    page_title="Qwen2.5-0.5B AI Studio (GGUF)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
FILENAME = "qwen2.5-0.5b-instruct-q4_k_m.gguf"

CONCISE_RULE = " Keep your response concise and complete with a clear ending within the token limit."

MODES = {
    "AI Chatbot": "You are a helpful, friendly, and smart AI assistant. Answer clearly and concisely." + CONCISE_RULE,
    "Coding Assistant": "You are an expert programmer. Write clean, bug-free code with brief explanations." + CONCISE_RULE,
    "Interview Bot": "You are a strict technical and HR interviewer. Ask one relevant interview question at a time, evaluate the user's answer, and give constructive feedback." + CONCISE_RULE,
    "Study Assistant": "You are a patient tutor. Explain complex topics in simple, easy-to-understand language with examples." + CONCISE_RULE,
    "Customer Support": "You are a polite customer support agent. Resolve user queries empathetically and professionally." + CONCISE_RULE,
    "AI Agent (Task Planner)": "You are an autonomous AI Agent. Break down the user's goal into a short, actionable step-by-step plan." + CONCISE_RULE,
    "Knowledge Assistant": "You are a general knowledge encyclopedia. Provide accurate, structured, short facts. If you are not 100% sure about any person, date, or fact, reply ONLY with: UNSURE",
    "Text to SQL": "You are a database expert. Convert the user's natural language request into an optimized SQL query. Output only the SQL query and a 1-line explanation.",
    "Sentiment Analysis": "Analyze the sentiment of the given text. Reply with: Sentiment (Positive/Negative/Neutral), Confidence %, and Key Emotions.",
    "Email Writer": "You are a professional copywriter. Write a short, polite, and effective email with a clear sign-off." + CONCISE_RULE,
    "Story Generator": "You are a creative fiction writer. Write a complete short story (120-200 words) with a beginning, twist, and clear ending.",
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


def is_model_unsure(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    unsure_markers = [
        "unsure",
        "i don't know",
        "i do not know",
        "not sure",
        "no verified information",
        "cannot verify",
    ]
    return any(marker in t for marker in unsure_markers)


def looks_like_entity_query(q: str) -> bool:
    ql = (q or "").strip().lower()
    prefixes = (
        "who is ",
        "who was ",
        "tell me about ",
        "about ",
        "biography of ",
        "info on ",
        "information about ",
    )
    return ql.startswith(prefixes) or (1 <= len(ql.split()) <= 3)


def fetch_wiki_context(query: str) -> tuple[str, str]:
    clean_q = re.sub(
        r"^(tell me about|who is|what is|who was|what was|explain|about|biography of|info on|information about|give me info on)\s+",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    ).strip(" ?.")
    search_term = clean_q or query.strip()

    headers = {"User-Agent": "QwenAIStudio/1.0 (streamlit-app)"}
    try:
        s_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": search_term,
                "limit": 3,
                "namespace": 0,
                "format": "json",
            },
            headers=headers,
            timeout=8,
        )
        s_resp.raise_for_status()
        data = s_resp.json()
        titles = data[1] if len(data) > 1 else []
        if not titles:
            return "", ""

        title_encoded = requests.utils.quote(titles[0].replace(" ", "_"))
        r_resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{title_encoded}",
            headers=headers,
            timeout=8,
        )
        r_resp.raise_for_status()
        info = r_resp.json()
        summary = (info.get("extract") or "").strip()
        url = (info.get("content_urls", {}).get("desktop", {}).get("page")) or ""
        return summary[:1200], url
    except Exception:
        return "", ""


@st.cache_resource(show_spinner=False)
def load_model():
    model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=2,
        n_batch=64,
        verbose=False,
    )


def generate_reply(llm, user_input, mode, history, max_tokens=256, temperature=0.4, continuation_of=None, system_override=None):
    sys_prompt = system_override or MODES.get(mode, MODES["AI Chatbot"])
    messages = [{"role": "system", "content": sys_prompt}]
    if mode in ["AI Chatbot", "Interview Bot", "Study Assistant", "Customer Support"]:
        for m in history[-2:]:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                messages.append({"role": m["role"], "content": m["content"][:500]})
    messages.append({"role": "user", "content": user_input.strip()})
    if continuation_of:
        messages.append({"role": "assistant", "content": continuation_of[-900:]})
        messages.append({"role": "user", "content": "Continue directly from where you stopped and finish cleanly."})
    try:
        response = llm.create_chat_completion(
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=0.85,
            repeat_penalty=1.15,
        )
        choice = response["choices"][0]
        content = (choice["message"]["content"] or "").strip()
        finish_reason = choice.get("finish_reason", "stop")
        return content, finish_reason
    except Exception as e:
        return f"⚠️ Generation interrupted: {e}", "error"


def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def top_chunks(text, query, chunk_size=700, k=2):
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), 550)]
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
if "last_truncated" not in st.session_state:
    st.session_state.last_truncated = False

with st.spinner("Loading Qwen2.5-0.5B GGUF (Q4_K_M, ~400 MB)..."):
    llm = load_model()

with st.sidebar:
    st.markdown("### ⚡ Workspace Controls")
    mode = st.selectbox("Active Mode", list(MODES.keys()))
    default_temp = 0.65 if mode == "Story Generator" else (0.15 if mode == "Knowledge Assistant" else 0.35)
    temperature = st.slider("Temperature", 0.1, 1.0, default_temp, 0.05)
    max_tokens = st.slider("Max Tokens", 64, 512, 384, 32)
    use_wiki_fallback = st.checkbox("Wikipedia Fallback (When Unsure)", value=True)
    if st.button("Clear Chat 🗑️", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_truncated = False
        st.rerun()
    st.caption(f"Model: `{FILENAME}` · Engine: `llama.cpp CPU`")

st.markdown(
    '<div class="saas-hero"><div class="saas-title">Qwen2.5-0.5B AI Studio (GGUF)</div>'
    "<div>4-bit Quantized · Low RAM · No API Key · 13 Modes + PDF Chat</div></div>",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="glass-kpi"><div class="kpi-label">Active Mode</div><div class="kpi-val">{mode}</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown('<div class="glass-kpi"><div class="kpi-label">Quantization</div><div class="kpi-val">Q4_K_M</div></div>', unsafe_allow_html=True)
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

    if st.session_state.last_truncated and len(st.session_state.messages) >= 2:
        if st.button("Continue Answer ↩️"):
            last_user = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"), "")
            last_assistant = st.session_state.messages[-1]["content"]
            with st.spinner("Continuing..."):
                more_reply, reason = generate_reply(
                    llm,
                    last_user,
                    mode,
                    st.session_state.messages[:-2],
                    max_tokens=min(max_tokens, 256),
                    temperature=temperature,
                    continuation_of=last_assistant,
                )
            st.session_state.messages[-1]["content"] = f"{last_assistant}\n\n{more_reply}".strip()
            st.session_state.last_truncated = reason == "length"
            st.rerun()

    prompt = st.chat_input(f"[{mode}] Ask anything...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        wiki_url = ""
        with st.chat_message("assistant"):
            with st.spinner("Generating..."):
                reply, reason = generate_reply(
                    llm,
                    prompt,
                    mode,
                    st.session_state.messages[:-1],
                    max_tokens=max_tokens,
                    temperature=0.15 if mode == "Knowledge Assistant" else temperature,
                )

            should_check_wiki = use_wiki_fallback and (
                is_model_unsure(reply)
                or (mode in ("Knowledge Assistant", "AI Chatbot") and looks_like_entity_query(prompt))
            )

            if should_check_wiki:
                with st.spinner("Checking Wikipedia..."):
                    wiki_info, wiki_url = fetch_wiki_context(prompt)
                if wiki_info:
                    grounded_prompt = (
                        "Answer ONLY using the Wikipedia facts below. Be concise and accurate.\n\n"
                        f"Facts:\n{wiki_info}\n\n"
                        f"Question: {prompt}"
                    )
                    reply, reason = generate_reply(
                        llm,
                        grounded_prompt,
                        "Knowledge Assistant",
                        [],
                        max_tokens=max_tokens,
                        temperature=0.15,
                        system_override="You answer strictly from verified Wikipedia context." + CONCISE_RULE,
                    )
                    reply = f"{reply}\n\nSource: [Wikipedia]({wiki_url})" if wiki_url else reply
                elif is_model_unsure(reply):
                    reply = "Mujhe is baare mein verified jaankari nahi mili (Wikipedia par bhi exact summary nahi mila)."

            st.markdown(reply)
            if reason == "length":
                st.caption("Output hit Max Tokens — use 'Continue Answer' above.")

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.last_truncated = reason == "length"
        if reason == "length":
            st.rerun()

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
                    q = f"Analyze this resume (Skills, Strengths, Areas of Improvement, Suitable Job Roles):\n\n{full_text[:1800]}"
                else:
                    if not question.strip():
                        st.warning("PDF Chat ke liye question likho.")
                        st.stop()
                    ctx = "\n---\n".join(top_chunks(full_text, question))
                    q = f"Answer strictly from context:\n{ctx}\n\nQuestion: {question}"
                with st.spinner("Analyzing..."):
                    ans, reason = generate_reply(llm, q, "Knowledge Assistant", [], max_tokens=max_tokens, temperature=0.3)
                st.markdown(ans)
                if reason == "length":
                    st.caption("Output hit Max Tokens — increase Max Tokens for a longer analysis.")
