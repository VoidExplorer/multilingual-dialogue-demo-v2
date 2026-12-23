import os
import re
import time
import streamlit as st
from models import (
    generate_gru,
    generate_mbart,
    generate_transformer,
    load_fast_models,
    load_mbart_lora,
)

MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "Elixir1/multilingual-dialogue-models-v2")

MODEL_OPTIONS = [
    "Model 1: GRU + Bahdanau Attention",
    "Model 2: Transformer From Scratch",
    "Model 3: mBART-large-50 (LoRA)",
]

# Exact v2 metrics (from Kaggle Stage 2 v2_metrics_summary.json)
BENCHMARK_ROWS = [
    {"Model": "Model 1: GRU + Attn", "Params (M)": "12.16", "Decoding": "beam (k=4)", "BLEU": 0.98, "BLEU EN": 1.26, "BLEU AR": 0.43, "chrF": 7.76, "Distinct-1": 0.2225, "Distinct-2": 0.4193, "PPL (8k BPE only)": "56.96"},
    {"Model": "Model 2: Scratch Transformer", "Params (M)": "8.79", "Decoding": "beam (k=4)", "BLEU": 1.07, "BLEU EN": 1.48, "BLEU AR": 0.18, "chrF": 9.03, "Distinct-1": 0.2221, "Distinct-2": 0.4213, "PPL (8k BPE only)": "41.40"},
    {"Model": "Model 3: mBART-large-50 (LoRA)", "Params (M)": "613.24 (2.36 trainable)", "Decoding": "beam (k=4)", "BLEU": 1.13, "BLEU EN": 1.52, "BLEU AR": 0.37, "chrF": 10.93, "Distinct-1": 0.3222, "Distinct-2": 0.5792, "PPL (8k BPE only)": "N/A (mBART tok)"},
]


def detect_language(text):
    return "ar" if re.search(r"[\u0600-\u06FF]", text) else "en"


@st.cache_resource(show_spinner=False)
def get_fast_bundle(repo_id):
    return load_fast_models(repo_id)


@st.cache_resource(show_spinner=False)
def get_mbart_bundle(repo_id):
    return load_mbart_lora(repo_id)


def run_model(fast_bundle, model_name, context_turns, lang, strategy, temperature):
    t0 = time.time()
    recent = context_turns[-3:]
    if model_name == MODEL_OPTIONS[0]:
        tagged = f"[{lang}] " + " <sep> ".join(recent)
        out = generate_gru(fast_bundle["gru"], fast_bundle["bpe"], tagged, fast_bundle["device"], strategy=strategy, temperature=temperature)
    elif model_name == MODEL_OPTIONS[1]:
        tagged = f"[{lang}] " + " <sep> ".join(recent)
        out = generate_transformer(fast_bundle["tf"], fast_bundle["bpe"], tagged, fast_bundle["device"], strategy=strategy, temperature=temperature)
    else:
        mb = get_mbart_bundle(MODEL_REPO_ID)
        joined = " <sep> ".join(recent)
        out = generate_mbart(mb["mbart"], mb["mbart_tok"], joined, lang, mb["device"], strategy=strategy, temperature=temperature)
    return out, round(time.time() - t0, 2)


st.set_page_config(page_title="Multilingual Dialogue Generator v2", page_icon="💬", layout="wide")
st.title("💬 Multilingual Neural Dialogue Generation v2 (EN & AR)")
st.caption("Multi-turn context (up to 3 previous turns joined with `<sep>`) powered by our **real trained v2 models**: packed GRU, scaled-embedding Scratch Transformer, and `mBART-large-50` + LoRA.")

for k, v in [("feedback_log", []), ("last_results", None), ("chat_history", [])]:
    if k not in st.session_state:
        st.session_state[k] = v

with st.spinner("Loading Model 1 (GRU) & Model 2 (Scratch Transformer) from Hugging Face Hub..."):
    try:
        fast_bundle = get_fast_bundle(MODEL_REPO_ID)
    except Exception as e:
        st.error(f"Could not load v2 models from `{MODEL_REPO_ID}`: {e}")
        st.info("Upload your trained v2 weights first using `python upload_v2_to_hf.py` (keeps v1 completely untouched).")
        st.stop()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Single Model", "Compare All 3 Models"], index=1)
    selected_model = st.selectbox("Choose Model", MODEL_OPTIONS, disabled=(mode == "Compare All 3 Models"))
    lang_choice = st.selectbox("Language", ["Auto-detect", "English ([en])", "Arabic ([ar])"])
    decoding_label = st.radio("Decoding Strategy", ["Beam Search (k=4)", "Greedy", "Top-p Sampling"])
    strategy = "beam" if "Beam" in decoding_label else ("greedy" if decoding_label == "Greedy" else "top-p")
    temperature = st.slider("Sampling Temperature", 0.3, 1.2, 0.7, 0.05, disabled=(strategy != "top-p"))
    if st.button("Clear Multi-Turn History"):
        st.session_state.chat_history = []
        st.toast("Conversation context cleared.")
    st.divider()
    st.caption(f"Model repo: `{MODEL_REPO_ID}`")
    st.caption(f"Device: `{fast_bundle['device']}`")
    st.caption("Context window: last 3 turns (`<sep>`). Model 3 LoRA lazy-loads on first use.")

tab_text, tab_chat, tab_file = st.tabs(["✍️ Single Message", "🗣️ Multi-Turn Chat", "📄 Upload .txt File"])
prompts_to_run = []
is_multiturn = False

with tab_text:
    examples = [
        "What do you usually do on weekends?",
        "How are you doing today?",
        "ماذا تفعل عادة في عطلة نهاية الأسبوع؟",
        "كيف حالك اليوم؟",
    ]
    cols_ex = st.columns(4)
    for col, ex in zip(cols_ex, examples):
        if col.button(ex, use_container_width=True):
            st.session_state["single_msg"] = ex

    single_msg = st.text_area("Type a message in English or Arabic:", key="single_msg", height=85, placeholder="Enter a message...")
    if st.button("Generate Reply", type="primary"):
        if not single_msg.strip():
            st.warning("Please enter a message first.")
        else:
            prompts_to_run = [single_msg.strip()]

with tab_chat:
    st.caption("Each reply remembers up to the **3 previous turns** (joined by `<sep>`). Uses the selected single model (or Model 3 in Compare mode).")
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.write(turn["content"])
    chat_in = st.chat_input("Send a message to continue the conversation...")
    if chat_in and chat_in.strip():
        prompts_to_run = [chat_in.strip()]
        is_multiturn = True

with tab_file:
    uploaded = st.file_uploader("Upload a UTF-8 `.txt` file (one message per line, max 10 lines):", type=["txt"])
    if st.button("Process Uploaded File", type="primary"):
        if uploaded is None:
            st.warning("Please upload a `.txt` file first.")
        else:
            try:
                lines = [ln.strip() for ln in uploaded.read().decode("utf-8").splitlines() if ln.strip()]
            except UnicodeDecodeError:
                st.error("File must be UTF-8 encoded.")
                lines = []
            if not lines:
                st.warning("No non-empty lines found.")
            else:
                if len(lines) > 10:
                    st.info("Processing the first 10 lines.")
                prompts_to_run = lines[:10]

if prompts_to_run:
    models_to_run = MODEL_OPTIONS if (mode == "Compare All 3 Models" and not is_multiturn) else ([selected_model] if mode == "Single Model" else [MODEL_OPTIONS[2]])
    try:
        if MODEL_OPTIONS[2] in models_to_run:
            with st.spinner("Loading Model 3 (`facebook/mbart-large-50` + LoRA adapter)..."):
                get_mbart_bundle(MODEL_REPO_ID)
        with st.spinner("Generating responses..."):
            if is_multiturn:
                msg = prompts_to_run[0]
                lang = detect_language(msg) if lang_choice == "Auto-detect" else ("en" if "English" in lang_choice else "ar")
                st.session_state.chat_history.append({"role": "user", "content": msg})
                turns = [t["content"] for t in st.session_state.chat_history]
                reply, elapsed = run_model(fast_bundle, models_to_run[0], turns, lang, strategy, temperature)
                st.session_state.chat_history.append({"role": "assistant", "content": reply or "(empty output)"})
                st.rerun()
            else:
                out_list = []
                for msg in prompts_to_run:
                    lang = detect_language(msg) if lang_choice == "Auto-detect" else ("en" if "English" in lang_choice else "ar")
                    row = {"message": msg, "lang": lang, "replies": []}
                    for m in models_to_run:
                        reply, elapsed = run_model(fast_bundle, m, [msg], lang, strategy, temperature)
                        row["replies"].append({"model": m, "reply": reply, "time": elapsed})
                    out_list.append(row)
                st.session_state.last_results = out_list
    except Exception as e:
        st.error(f"Inference error: {e}")

if st.session_state.last_results:
    st.divider()
    st.subheader("Generated Responses")
    for idx, item in enumerate(st.session_state.last_results):
        st.markdown(f"**Input (`[{item['lang']}]`):** {item['message']}")
        cols = st.columns(len(item["replies"]))
        for c, r in zip(cols, item["replies"]):
            with c:
                with st.container(border=True):
                    st.markdown(f"**{r['model']}**")
                    st.write(r["reply"] if r["reply"] else "*(empty output)*")
                    st.caption(f"Latency: {r['time']}s | Strategy: {decoding_label}")
                    f1, f2 = st.columns(2)
                    if f1.button("👍 Helpful", key=f"up_{idx}_{r['model']}"):
                        st.session_state.feedback_log.append((r["model"], item["lang"], "Helpful"))
                        st.toast("Saved 👍")
                    if f2.button("👎 Off", key=f"dn_{idx}_{r['model']}"):
                        st.session_state.feedback_log.append((r["model"], item["lang"], "Off"))
                        st.toast("Saved 👎")

with st.expander("📊 v2 Benchmark Results & Plots"):
    st.dataframe(BENCHMARK_ROWS, use_container_width=True, hide_index=True)
    st.caption("Perplexity is reported only within the shared 8k BPE tokenizer (Models 1 & 2); Model 3 uses mBART-50's tokenizer so its perplexity is not compared directly.")
    for img, cap in [("loss_curves_v2.png", "Training & Validation Loss Curves"), ("gru_attention.png", "GRU Bahdanau Attention Heatmap")]:
        if os.path.exists(img):
            st.image(img, caption=cap)

if st.session_state.feedback_log:
    with st.expander(f"📝 Session Feedback ({len(st.session_state.feedback_log)} ratings)"):
        st.table([{"Model": m, "Lang": l, "Rating": r} for m, l, r in st.session_state.feedback_log])
