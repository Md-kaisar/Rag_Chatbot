"""
llm_router.py
-------------
Routes LLM calls to OpenRouter using the OpenAI-compatible SDK.
Supports all 6 configured models with streaming responses.
"""

from openai import OpenAI

# ── Available models ──────────────────────────────────────────────────────────
AVAILABLE_MODELS = {
    
    "Step 3.5 Flash (StepFun)":     "stepfun/step-3.5-flash",
    "Nemotron Super 120B (Nvidia)": "nvidia/nemotron-3-super-120b-a12b",
    "GLM 4.5 Air (Z-AI)":           "z-ai/glm-4.5-air",
    "Nemotron Nano 12B (Nvidia)":   "nvidia/nemotron-nano-12b-v2-vl:free",
    "GPT-OSS 120B (OpenAI)":        "openai/gpt-oss-120b:free",
    "Gemma 4 31B (Google)":         "google/gemma-4-31b-it",
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
SITE_URL = "http://localhost:8501"
SITE_NAME = "RAG Chatbot"


def build_client(api_key: str) -> OpenAI:
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


def build_prompt(context_docs: list, question: str) -> list:
    """
    Construct the messages list for the LLM.
    Injects retrieved context chunks before the user question.
    """
    context_text = "\n\n---\n\n".join(
        [f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
         for doc in context_docs]
    )

    system_msg = (
        "You are a helpful AI assistant. Answer the user's question based ONLY "
        "on the provided document context below. If the answer is not in the "
        "context, say so honestly.\n\n"
        f"CONTEXT:\n{context_text}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": question},
    ]


def stream_response(api_key: str, model_id: str, messages: list):
    """
    Generator that yields streamed text tokens from OpenRouter.
    Usage:
        for token in stream_response(api_key, model_id, messages):
            print(token, end="")
    """
    client = build_client(api_key)
    stream = client.chat.completions.create(
        extra_headers={
            "HTTP-Referer": SITE_URL,
            "X-OpenRouter-Title": SITE_NAME,
        },
        model=model_id,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def get_response(api_key: str, model_id: str, messages: list) -> str:
    """
    Non-streaming call — returns full response as a string.
    Used for voice TTS output where we need the complete answer first.
    """
    client = build_client(api_key)
    response = client.chat.completions.create(
        extra_headers={
            "HTTP-Referer": SITE_URL,
            "X-OpenRouter-Title": SITE_NAME,
        },
        model=model_id,
        messages=messages,
    )
    return response.choices[0].message.content