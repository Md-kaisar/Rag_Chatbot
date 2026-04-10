"""
app.py
------
Main Streamlit application for the RAG Chatbot.

FIXES:
  1. Unified chat input box (like ChatGPT) — voice transcript fills it, send works for both
  2. Voice input → actual query submission via st.session_state + st.rerun()
  3. TTS via components.html() so the <script> actually executes
  4. Speaker button (muted by default) — clicking mute immediately stops speech
  5. model_id NameError fixed — defined inside if query: block
"""

import streamlit as st
import streamlit.components.v1 as components

from retrievers import (
    load_file, chunk_documents, SUPPORTED_EXTENSIONS,
    ingest_documents, query_collection, delete_collection,
    list_collections, collection_doc_count,
)
from utils import AVAILABLE_MODELS, build_prompt, stream_response

import os
from dotenv import load_dotenv
load_dotenv ()

Openrouter_API_KEY = os.getenv("Openrouter_API_KEY")
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}
.user-bubble {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0;
    max-width: 80%;
    margin-left: auto;
    font-size: 15px;
    line-height: 1.5;
}
.bot-bubble {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    color: #e8e8f0;
    padding: 12px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 6px 0;
    max-width: 85%;
    font-size: 15px;
    line-height: 1.6;
}
.msg-label {
    font-size: 11px;
    opacity: 0.5;
    margin-bottom: 3px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.source-pill {
    display: inline-block;
    background: rgba(102,126,234,0.25);
    border: 1px solid rgba(102,126,234,0.4);
    color: #a5b4fc;
    font-size: 11px;
    padding: 2px 10px;
    border-radius: 20px;
    margin: 3px 3px 0 0;
}
.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 12px 16px;
    text-align: center;
}
.metric-val {
    font-size: 24px;
    font-weight: 700;
    color: #a5b4fc;
}
.metric-label {
    font-size: 12px;
    color: rgba(255,255,255,0.5);
    margin-top: 2px;
}
div[data-testid="stMarkdownContainer"] p { color: #d1d5db; }
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    color: white !important;
    border-radius: 12px !important;
}
.stButton > button {
    border-radius: 10px !important;
    font-weight: 500 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],
        "api_key": Openrouter_API_KEY,
        "selected_model": list(AVAILABLE_MODELS.keys())[0],
        "active_collection": None,
        "voice_enabled": False,
        "pending_voice_query": "",
        "tts_enabled": False,        # ← speaker muted by default
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── TTS via components.html so <script> actually executes ─────────────────────
def speak(text: str):
    """Render a hidden component that fires SpeechSynthesis."""
    if not text:
        return
    safe = text.replace("`", "'").replace('"', "'").replace("\n", " ")[:800]
    components.html(f"""
    <script>
    (function() {{
        window.parent.speechSynthesis.cancel();
        const u = new window.parent.SpeechSynthesisUtterance("{safe}");
        u.rate  = 0.95;
        u.pitch = 1.0;
        u.lang  = 'en-US';
        setTimeout(() => window.parent.speechSynthesis.speak(u), 150);
    }})();
    </script>
    """, height=0, scrolling=False)


def stop_speaking():
    """Immediately cancel any ongoing speech."""
    components.html("""
    <script>
        window.parent.speechSynthesis.cancel();
    </script>
    """, height=0, scrolling=False)


# ── Voice input component ─────────────────────────────────────────────────────
VOICE_INPUT_HTML = """
<div style="display:flex;align-items:center;gap:12px;padding:6px 0;">
  <button id="voiceBtn" onclick="toggleVoice()"
    style="background:linear-gradient(135deg,#ef4444,#b91c1c);
           color:white;border:none;border-radius:50%;
           width:52px;height:52px;font-size:22px;cursor:pointer;
           box-shadow:0 4px 15px rgba(239,68,68,0.4);
           transition:all .25s ease;flex-shrink:0;">🎤</button>
  <div>
    <div id="vstatus" style="font-size:13px;color:#9ca3af;">Click mic to speak</div>
    <div id="vtranscript" style="font-size:14px;color:#e2e8f0;min-height:18px;margin-top:3px;"></div>
  </div>
</div>

<script>
let recog = null, active = false;

function toggleVoice() {
    const SRClass = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SRClass) {
        document.getElementById('vstatus').textContent = '❌ Not supported in this browser';
        return;
    }
    if (active) { recog && recog.stop(); return; }

    recog = new SRClass();
    recog.lang = 'en-US';
    recog.interimResults = true;
    recog.maxAlternatives = 1;

    const btn = document.getElementById('voiceBtn');

    recog.onstart = () => {
        active = true;
        btn.style.transform = 'scale(1.15)';
        btn.style.boxShadow = '0 0 0 12px rgba(239,68,68,0.25)';
        document.getElementById('vstatus').textContent = '🔴 Listening…';
        document.getElementById('vtranscript').textContent = '';
    };

    recog.onresult = (e) => {
        let finalText = '', interimText = '';
        for (let i = e.resultIndex; i < e.results.length; i++) {
            const t = e.results[i][0].transcript;
            if (e.results[i].isFinal) finalText += t;
            else interimText += t;
        }
        document.getElementById('vtranscript').textContent = finalText || interimText;

        if (finalText.trim()) {
            const transcript = finalText.trim();
            const findAndFill = () => {
                const inputs = window.parent.document.querySelectorAll('input[type="text"]');
                const chatInput = Array.from(inputs).find(
                    el => el.placeholder && el.placeholder.includes('Ask about your documents')
                );
                if (chatInput) {
                    const nativeInputValueSetter = Object.getOwnPropertyDescriptor(
                        window.HTMLInputElement.prototype, 'value').set;
                    nativeInputValueSetter.call(chatInput, transcript);
                    chatInput.dispatchEvent(new Event('input', { bubbles: true }));
                    chatInput.dispatchEvent(new Event('change', { bubbles: true }));
                    document.getElementById('vstatus').textContent = '✅ Ready — click Send';
                } else {
                    window.parent.postMessage({
                        type: 'streamlit:setComponentValue',
                        value: transcript
                    }, '*');
                    document.getElementById('vstatus').textContent = '✅ Transcript ready';
                }
            };
            setTimeout(findAndFill, 100);
        }
    };

    recog.onerror = (e) => {
        document.getElementById('vstatus').textContent = '❌ Error: ' + e.error;
        resetBtn();
    };
    recog.onend = () => resetBtn();
    recog.start();
}

function resetBtn() {
    active = false;
    const btn = document.getElementById('voiceBtn');
    btn.style.transform = 'scale(1)';
    btn.style.boxShadow = '0 4px 15px rgba(239,68,68,0.4)';
    document.getElementById('vstatus').textContent = 'Click mic to speak again';
}
</script>
"""


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 RAG Chatbot")
    st.markdown("---")

    st.markdown("### 🔑 API Key")
    key_in = st.text_input("key", value=st.session_state.api_key,
                            type="password", placeholder="sk-or-...",
                            label_visibility="collapsed")
    if key_in:
        st.session_state.api_key = key_in

    st.markdown("### 🤖 LLM Model")
    st.session_state.selected_model = st.selectbox(
        "model", list(AVAILABLE_MODELS.keys()),
        index=list(AVAILABLE_MODELS.keys()).index(st.session_state.selected_model),
        label_visibility="collapsed")
    st.caption(f"`{AVAILABLE_MODELS[st.session_state.selected_model]}`")

    st.markdown("---")
    st.markdown("### 📁 Upload Documents")
    col_name_in = st.text_input("Collection name", placeholder="e.g. lecture-notes")
    uploaded = st.file_uploader(
        "files", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True, label_visibility="collapsed")

    if st.button("⚡ Ingest", use_container_width=True,
                 disabled=not (uploaded and col_name_in.strip())):
        cname = col_name_in.strip().replace(" ", "_")
        total = 0
        with st.spinner("Ingesting..."):
            for f in uploaded:
                try:
                    docs = load_file(f.read(), f.name)
                    chunks = chunk_documents(docs)
                    n = ingest_documents(chunks, cname)
                    total += n
                    st.success(f"✓ {f.name} → {n} chunks")
                except Exception as e:
                    st.error(f"✗ {f.name}: {e}")
        if total:
            st.session_state.active_collection = cname
            st.info(f"🎉 {total} chunks stored in `{cname}`")

    st.markdown("---")
    st.markdown("### 🗂 Collections")
    collections = list_collections()
    if collections:
        for col in collections:
            c1, c2 = st.columns([3, 1])
            cnt = collection_doc_count(col)
            is_active = col == st.session_state.active_collection
            with c1:
                lbl = f"{'✅ ' if is_active else ''}{col} ({cnt})"
                if st.button(lbl, key=f"sel_{col}", use_container_width=True):
                    st.session_state.active_collection = col
                    st.rerun()
            with c2:
                if st.button("🗑", key=f"del_{col}"):
                    delete_collection(col)
                    if st.session_state.active_collection == col:
                        st.session_state.active_collection = None
                    st.rerun()
    else:
        st.caption("No collections yet.")

    st.markdown("---")
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:18px 0 8px;">
  <h1 style="font-size:2rem;font-weight:700;
     background:linear-gradient(135deg,#a5b4fc,#818cf8,#c084fc);
     -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
    🧠 Document RAG Chatbot
  </h1>
  <p style="color:#9ca3af;font-size:14px;">
    Upload docs · Ask questions · Get answers with voice or text
  </p>
</div>""", unsafe_allow_html=True)


# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
        <div style="display:flex;justify-content:flex-end;margin:6px 0;">
          <div>
            <div class="msg-label" style="text-align:right;color:#a5b4fc;">You</div>
            <div class="user-bubble">{msg["content"]}</div>
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        pills = "".join(
            f'<span class="source-pill">📄 {s}</span>'
            for s in set(msg.get("sources", []))
        )
        src_html = f'<div style="margin-top:6px;">{pills}</div>' if pills else ""
        st.markdown(f"""
        <div style="display:flex;justify-content:flex-start;margin:6px 0;">
          <div>
            <div class="msg-label" style="color:#c084fc;">🤖 Assistant</div>
            <div class="bot-bubble">{msg["content"]}{src_html}</div>
          </div>
        </div>""", unsafe_allow_html=True)

        # Speak the last assistant message only if TTS is enabled
        if st.session_state.tts_enabled and msg == st.session_state.messages[-1]:
            speak(msg["content"])


# ── Unified input row ─────────────────────────────────────────────────────────
st.markdown("---")

# Voice mic component
components.html(VOICE_INPUT_HTML, height=90)

# Input row: [🔇/🔊] [text input] [Send]
col_spk, col_input, col_send = st.columns([1, 5, 1])

with col_spk:
    speaker_icon = "🔊" if st.session_state.tts_enabled else "🔇"
    if st.button(speaker_icon, key="tts_toggle", help="Toggle voice output"):
        st.session_state.tts_enabled = not st.session_state.tts_enabled
        # If just muted → immediately stop any ongoing speech
        if not st.session_state.tts_enabled:
            stop_speaking()
        st.rerun()

with col_input:
    default_val = st.session_state.pop("pending_voice_query", "") or ""
    user_q = st.text_input(
        "Question",
        value=default_val,
        placeholder="Ask about your documents… (or use the mic above)",
        label_visibility="collapsed",
        key="main_input",
    )

with col_send:
    send = st.button("Send ➤", type="primary", use_container_width=True)


# ── Determine final query ─────────────────────────────────────────────────────
query = None
if send and user_q.strip():
    query = user_q.strip()


# ── Process query ─────────────────────────────────────────────────────────────
if query:
    if not st.session_state.api_key:
        st.warning("⚠️ Add your OpenRouter API key in the sidebar.")
        st.stop()
    if not st.session_state.active_collection:
        st.warning("⚠️ Upload and ingest documents first, then select a collection.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})

    # model_id defined here, inside the block where it is used
    model_id = AVAILABLE_MODELS[st.session_state.selected_model]

    with st.spinner("Searching and generating answer…"):
        context_docs = query_collection(query, st.session_state.active_collection, top_k=5)
        messages_payload = build_prompt(context_docs, query)
        sources = list({d.metadata.get("source", "unknown") for d in context_docs})

    # Always stream the response
    full = ""
    ph = st.empty()
    for tok in stream_response(st.session_state.api_key, model_id, messages_payload):
        full += tok
        ph.markdown(
            f'<div class="bot-bubble" style="max-width:85%;">{full}▌</div>',
            unsafe_allow_html=True,
        )
    ph.empty()

    st.session_state.messages.append(
        {"role": "assistant", "content": full, "sources": sources}
    )

    # Speak only if speaker is unmuted
    if st.session_state.tts_enabled and full:
        speak(full)

    st.rerun()


# ── Empty state ───────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center;padding:50px 20px;color:#6b7280;">
      <div style="font-size:52px;margin-bottom:14px;">📄</div>
      <div style="font-size:17px;font-weight:500;color:#9ca3af;margin-bottom:10px;">
        Ready to answer your questions
      </div>
      <div style="font-size:13px;line-height:2;">
        1. Paste your OpenRouter API key in the sidebar<br>
        2. Upload documents (PDF, DOCX, PPTX, TXT, JSON, CSV)<br>
        3. Click ⚡ Ingest to process them<br>
        4. Type a question below — or click 🎤 to speak it
      </div>
    </div>
    """, unsafe_allow_html=True)