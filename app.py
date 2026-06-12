import os
import json
import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import TextVectorization

SAVE_DIR = "saved_model"

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

st.set_page_config(
    page_title="English → Telugu Translator",
    page_icon="🌐",
    layout="centered",
)

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_data():
    from utils.model import build_transformer

    with open(os.path.join(SAVE_DIR, "config.json")) as f:
        config = json.load(f)

    transformer = build_transformer(
        vocab_size=config["vocab_size"],
        sequence_length=config["sequence_length"],
        embed_dim=config.get("embed_dim", 64),
        dense_dim=config.get("dense_dim", 128),
        num_heads=config.get("num_heads", 2),
        num_layers=config.get("num_layers", 3),
    )
    transformer.load_weights(os.path.join(SAVE_DIR, "transformer_weights.weights.h5"))

    with open(os.path.join(SAVE_DIR, "source_vocab.txt"), encoding="utf-8") as f:
        source_vocab = [line.strip() for line in f if line.strip()]

    with open(os.path.join(SAVE_DIR, "target_vocab.txt"), encoding="utf-8") as f:
        target_vocab = [line.strip() for line in f if line.strip()]

    with open(os.path.join(SAVE_DIR, "index_lookup.json"), encoding="utf-8") as f:
        index_lookup_raw = json.load(f)
    index_lookup = {int(k): v for k, v in index_lookup_raw.items()}

    source_vectorization = TextVectorization(
        max_tokens=config["vocab_size"],
        output_mode="int",
        output_sequence_length=config["sequence_length"],
    )
    source_vectorization.set_vocabulary(source_vocab)

    target_vectorization = TextVectorization(
        max_tokens=config["vocab_size"],
        standardize=None,
        output_mode="int",
        output_sequence_length=config["sequence_length"],
    )
    target_vectorization.set_vocabulary(target_vocab)

    return transformer, source_vectorization, target_vectorization, index_lookup, config


if not os.path.exists(SAVE_DIR):
    st.error(
        "No trained model found. Run `python train.py` first to train and save the model."
    )
    st.stop()

transformer, source_vectorization, target_vectorization, index_lookup, config = (
    load_model_and_data()
)
sequence_length = config["sequence_length"]


def translate(sentence):
    encoder_input_test = source_vectorization([sentence])
    decoded_sentence = "start"

    for i in range(sequence_length - 1):
        tokenized_target = target_vectorization([decoded_sentence])[:, :-1]
        predictions = transformer.predict(
            [encoder_input_test, tokenized_target], verbose=0
        )
        sampled_token_index = np.argmax(predictions[0, i, :])
        sampled_token = index_lookup.get(sampled_token_index, "")
        if sampled_token == "end":
            break
        decoded_sentence += " " + sampled_token

    return decoded_sentence.replace("start ", "")


st.markdown("""
<style>
.main-title{
    text-align:center;
    font-size:50px;
    font-weight:800;
    color:#4F46E5;
    margin-bottom:5px;
}

.sub-title{
    text-align:center;
    color:gray;
    margin-bottom:30px;
}

.result-box{
    background:#f8fafc;
    border-radius:15px;
    padding:20px;
    border:1px solid #e2e8f0;
    margin-top:15px;
}

.result-text{
    font-size:28px;
    font-weight:bold;
    color:#111827;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🌐 English → Telugu Translator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Transformer Based Neural Machine Translation</div>',
    unsafe_allow_html=True
)

col1,col2=st.columns([6,1])

with col1:
    input_text=st.text_area(
        "Enter English Sentence",
        height=150,
        placeholder="Type something like: I like coffee"
    )

with col2:
    st.write("")
    st.write("")
    translate_btn=st.button(
        "Translate",
        use_container_width=True
    )

if translate_btn:

    if input_text.strip()=="":

        st.warning(
            "Please enter text."
        )

    else:

        with st.spinner(
            "Translating..."
        ):

            result=translate(
                input_text
            )

        st.markdown(
            """
            <h3 style='margin-top:20px'>
            Telugu Translation
            </h3>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-text">
                {result}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("---")

st.subheader("Quick Examples")

c1,c2,c3,c4,c5=st.columns(5)

with c1:
    if st.button("I like coffee"):
        st.session_state["sample"]="i like coffee"

with c2:
    if st.button("Good night"):
        st.session_state["sample"]="good night"

with c3:
    if st.button("Thank you"):
        st.session_state["sample"]="thank you"

with c4:
    if st.button("How are you"):
        st.session_state["sample"]="how are you"

with c5:
    if st.button("Good morning"):
        st.session_state["sample"]="good morning"

if "sample" in st.session_state:

    result=translate(
        st.session_state["sample"]
    )

    st.markdown(
        f"""
        <div class="result-box">
            <b>English:</b><br>
            {st.session_state["sample"]}

            <hr>

            <b>Telugu:</b><br>
            <span class="result-text">
            {result}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    """
    <div class="footer">
    Built using Transformer Encoder-Decoder Architecture • TensorFlow • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
