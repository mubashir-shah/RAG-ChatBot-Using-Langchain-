__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import os
import requests
import gradio as gr
from typing import List, Optional, Any
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.llms import LLM
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

# configuration
CHROMA_PATH = r"chroma_db"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)

    def _embed_text(self, text: str) -> List[float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GOOGLE_API_KEY}"
        payload = {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]}
        }
        response = requests.post(url, json=payload)
        if response.status_code != 200:
            raise Exception(f"Gemini Embedding Error: {response.text}")
        return response.json()["embedding"]["values"]

class GeminiLLM(LLM):
    model_name: str = "gemini-flash-latest"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={GOOGLE_API_KEY}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}]
        }
        response = requests.post(url, json=payload)
        if response.status_code != 200:
            raise Exception(f"Gemini LLM Error: {response.text}")
        
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]

    @property
    def _llm_type(self) -> str:
        return "gemini"

# initiate the models
embeddings_model = GeminiEmbeddings()
llm = GeminiLLM()

# connect to the chromadb
vector_store = Chroma(
    collection_name="Bot_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH, 
)

num_results = 5
retriever = vector_store.as_retriever(search_kwargs={'k': num_results})

def user_submit(message, history):
    """Instantly show the user message in the chat."""
    history = history + [(message, None)]
    return "", history

def bot_respond(history):
    """Generate the bot response for the last user message."""
    message = history[-1][0]
    try:
        docs = retriever.invoke(message)
        knowledge = "\n\n".join([doc.page_content for doc in docs])

        rag_prompt = f"""
        You are a highly sophisticated RAG Assistant. 
        Your task is to provide concise, accurate, and professional answers based ONLY on the provided knowledge.
        Knowledge: {knowledge}
        Question: {message}
        History: {history[:-1]}
        """

        bot_message = llm._call(rag_prompt)
        history[-1] = (message, bot_message)
    except Exception as e:
        history[-1] = (message, f"Error: {str(e)}")
    return history

# ──────────────────────────────────────────────────────────────────────────────
# PREMIUM UI — Deep Ocean Dark Theme
# ──────────────────────────────────────────────────────────────────────────────

custom_css = """
/* ── Keyframe Animations ─────────────────────────────────────────────────── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: .55; transform: scale(1.25); }
}
@keyframes shimmer {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* ── Page & Container ────────────────────────────────────────────────────── */
body {
    background: #0a0e1a !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 50% -20%, rgba(99,102,241,.12), transparent),
        radial-gradient(ellipse 60% 40% at 80% 100%, rgba(168,85,247,.08), transparent) !important;
    min-height: 100vh;
}

.gradio-container {
    max-width: 880px !important;
    margin: 40px auto !important;
    border: 1px solid rgba(99,102,241,.15) !important;
    border-radius: 24px !important;
    box-shadow:
        0 4px 6px rgba(0,0,0,.2),
        0 24px 60px rgba(0,0,0,.45),
        inset 0 1px 0 rgba(255,255,255,.04) !important;
    background: rgba(17,24,39,.82) !important;
    backdrop-filter: blur(20px) saturate(1.4) !important;
    -webkit-backdrop-filter: blur(20px) saturate(1.4) !important;
    padding: 36px 32px 24px !important;
    animation: fadeInUp .65s cubic-bezier(.22,1,.36,1) both;
}

/* ── Header ──────────────────────────────────────────────────────────────── */
#app-header { text-align: center; margin-bottom: 28px; position: relative; }

#app-header h1 {
    font-family: 'Inter', system-ui, sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    letter-spacing: -1.5px;
    background: linear-gradient(135deg, #818cf8 0%, #a78bfa 30%, #c084fc 60%, #e879f9 100%);
    background-size: 200% 200%;
    animation: shimmer 6s ease infinite;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 2px;
    line-height: 1.15;
}

.subtitle-text {
    color: #64748b !important;
    font-size: 0.95rem !important;
    font-weight: 400 !important;
    letter-spacing: 0.5px;
    margin: 0 !important;
}

/* Status indicator */
.status-row {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    margin-top: 10px;
    padding: 5px 14px;
    background: rgba(99,102,241,.08);
    border: 1px solid rgba(99,102,241,.15);
    border-radius: 20px;
}
.status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #34d399;
    display: inline-block;
    animation: pulse 2.2s ease-in-out infinite;
    box-shadow: 0 0 6px rgba(52,211,153,.5);
}
.status-label {
    font-size: 0.75rem;
    color: #94a3b8;
    font-weight: 500;
    letter-spacing: 0.3px;
}

/* ── Chatbot Area ────────────────────────────────────────────────────────── */
#chatbot {
    background: rgba(10,14,26,.55) !important;
    border: 1px solid rgba(51,65,85,.45) !important;
    border-radius: 16px !important;
    margin-bottom: 16px !important;
}

#chatbot .message-wrap {
    padding: 12px 16px !important;
}

/* User bubble */
#chatbot .bot.svelte-1s78gfg, #chatbot .bot {
    background: linear-gradient(135deg, #1e293b 0%, #1a2332 100%) !important;
    border: 1px solid rgba(51,65,85,.35) !important;
    border-radius: 16px 16px 16px 4px !important;
    color: #e2e8f0 !important;
    box-shadow: 0 2px 8px rgba(0,0,0,.15) !important;
}
#chatbot .user.svelte-1s78gfg, #chatbot .user {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
    border: none !important;
    border-radius: 16px 16px 4px 16px !important;
    color: #ffffff !important;
    box-shadow: 0 2px 12px rgba(79,70,229,.3) !important;
}

/* ── Input Row ───────────────────────────────────────────────────────────── */
#input-row {
    background: rgba(30,41,59,.65) !important;
    border: 1px solid rgba(51,65,85,.5) !important;
    border-radius: 16px !important;
    padding: 6px 8px 6px 18px !important;
    transition: border-color .25s ease, box-shadow .25s ease;
}
#input-row:focus-within {
    border-color: rgba(99,102,241,.5) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,.1), 0 2px 12px rgba(99,102,241,.08) !important;
}

#input-row textarea,
#input-row input {
    background: transparent !important;
    border: none !important;
    color: #f1f5f9 !important;
    font-size: 0.95rem !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    caret-color: #818cf8 !important;
}
#input-row textarea::placeholder,
#input-row input::placeholder {
    color: #475569 !important;
    font-style: italic;
}

/* ── Send Button ─────────────────────────────────────────────────────────── */
.send-btn {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.3px;
    padding: 10px 22px !important;
    transition: all .25s cubic-bezier(.22,1,.36,1) !important;
    box-shadow: 0 2px 10px rgba(99,102,241,.25) !important;
    min-width: 110px !important;
}
.send-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(99,102,241,.4) !important;
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #9333ea 100%) !important;
}
.send-btn:active {
    transform: translateY(0px) !important;
    box-shadow: 0 1px 6px rgba(99,102,241,.3) !important;
}

/* ── Clear / New Chat Button ─────────────────────────────────────────────── */
.clear-btn {
    background: transparent !important;
    color: #64748b !important;
    border: 1px solid rgba(51,65,85,.45) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 8px 18px !important;
    transition: all .2s ease !important;
}
.clear-btn:hover {
    color: #e2e8f0 !important;
    border-color: rgba(99,102,241,.35) !important;
    background: rgba(99,102,241,.06) !important;
}

/* ── Footer Credit ───────────────────────────────────────────────────────── */
#credit-footer {
    text-align: center;
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid rgba(51,65,85,.25);
}
#credit-footer p {
    font-size: 0.72rem;
    color: #475569;
    letter-spacing: 0.4px;
    margin: 0;
}
#credit-footer span.tech {
    color: #64748b;
    font-weight: 500;
}

/* ── Hide default Gradio footer ──────────────────────────────────────────── */
footer { visibility: hidden !important; display: none !important; }

/* ── Scrollbar styling ───────────────────────────────────────────────────── */
#chatbot ::-webkit-scrollbar { width: 5px; }
#chatbot ::-webkit-scrollbar-track { background: transparent; }
#chatbot ::-webkit-scrollbar-thumb { background: rgba(99,102,241,.25); border-radius: 10px; }
#chatbot ::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,.4); }
"""

# ── Premium Theme ────────────────────────────────────────────────────────────
theme = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.violet,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    # Backgrounds
    body_background_fill="#0a0e1a",
    body_background_fill_dark="#0a0e1a",
    block_background_fill="rgba(17,24,39,.65)",
    block_background_fill_dark="rgba(17,24,39,.65)",
    # Borders
    block_border_width="1px",
    block_border_color="rgba(51,65,85,.35)",
    block_border_color_dark="rgba(51,65,85,.35)",
    border_color_primary="rgba(51,65,85,.35)",
    border_color_primary_dark="rgba(51,65,85,.35)",
    # Text
    body_text_color="#e2e8f0",
    body_text_color_dark="#e2e8f0",
    block_label_text_color="#94a3b8",
    block_label_text_color_dark="#94a3b8",
    block_title_text_color="#f1f5f9",
    block_title_text_color_dark="#f1f5f9",
    # Buttons
    button_primary_background_fill="linear-gradient(135deg, #6366f1, #a855f7)",
    button_primary_background_fill_hover="linear-gradient(135deg, #4f46e5, #9333ea)",
    button_primary_text_color="#ffffff",
    button_primary_border_color="transparent",
    button_secondary_background_fill="transparent",
    button_secondary_background_fill_hover="rgba(99,102,241,.08)",
    button_secondary_border_color="rgba(51,65,85,.45)",
    button_secondary_text_color="#94a3b8",
    # Radii
    block_radius="16px",
    # Shadows
    block_shadow="0 4px 16px rgba(0,0,0,.2)",
    block_shadow_dark="0 4px 16px rgba(0,0,0,.35)",
    # Input
    input_background_fill="rgba(30,41,59,.5)",
    input_background_fill_dark="rgba(30,41,59,.5)",
    input_border_color="rgba(51,65,85,.4)",
    input_border_color_dark="rgba(51,65,85,.4)",
)

# ── App Layout ───────────────────────────────────────────────────────────────
with gr.Blocks(css=custom_css, theme=theme, title="RAG Chatbot — Document Intelligence") as demo:

    # Header
    with gr.Column(elem_id="app-header"):
        gr.Markdown("# ✦ RAG CHATBOT")
        gr.Markdown("Enterprise Document Intelligence Engine", elem_classes="subtitle-text")
        gr.HTML("""
            <div class="status-row">
                <span class="status-dot"></span>
                <span class="status-label">AI‑Powered  ·  Gemini Flash</span>
            </div>
        """)

    # Chat area
    chatbot = gr.Chatbot(
        elem_id="chatbot",
        height=350,
        show_label=False,
        avatar_images=(None, "bot_avatar.png"),
        bubble_full_width=False,
    )

    # Input row
    with gr.Row(elem_id="input-row"):
        msg = gr.Textbox(
            placeholder="Ask anything about your documents…",
            show_label=False,
            scale=8,
            container=False,
            lines=1,
            max_lines=3,
        )
        submit_btn = gr.Button(
            "⚡ Send",
            variant="primary",
            scale=2,
            elem_classes="send-btn",
            min_width=110,
        )

    # Clear button row
    with gr.Row():
        gr.ClearButton(
            [msg, chatbot],
            value="🗑  New Chat",
            elem_classes="clear-btn",
        )

    # Footer
    gr.HTML("""
        <div id="credit-footer">
            <p>Powered by <span class="tech">Google Gemini</span> · <span class="tech">LangChain</span> · <span class="tech">ChromaDB</span></p>
        </div>
    """)

    # Event bindings — user message appears instantly, then bot responds
    msg.submit(user_submit, [msg, chatbot], [msg, chatbot]).then(
        bot_respond, chatbot, chatbot
    )
    submit_btn.click(user_submit, [msg, chatbot], [msg, chatbot]).then(
        bot_respond, chatbot, chatbot
    )

# ── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch()