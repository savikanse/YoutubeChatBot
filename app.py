import streamlit as st

from ytchatbot import (
    load_vectorstore,
    build_chain,
)

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
)

st.title("🎥 YouTube RAG Chatbot")

st.write(
    "Ask questions about any YouTube video using RAG."
)

# ---------------- Sidebar ---------------- #

video_id = st.sidebar.text_input(
    "YouTube Video ID",
    placeholder="dQw4w9WgXcQ",
)

if video_id:
    st.sidebar.video(
        f"https://www.youtube.com/watch?v={video_id}"
    )

# ---------------- Cache ---------------- #

@st.cache_resource(show_spinner=False)
def load_chain(video_id):

    vectorstore = load_vectorstore(video_id)

    return build_chain(vectorstore)


# ---------------- Session State ---------------- #

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_video" not in st.session_state:
    st.session_state.current_video = None

if "chain" not in st.session_state:
    st.session_state.chain = None

# ---------------- Load Video ---------------- #

if video_id:

    if st.session_state.current_video != video_id:

        with st.spinner("Loading video..."):

            st.session_state.chain = load_chain(video_id)
            st.session_state.current_video = video_id

            # Clear old conversation
            st.session_state.messages = []

# ---------------- Chat History ---------------- #

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------- Chat ---------------- #

query = st.chat_input(
    "Ask a question about the video..."
)

if query:

    if st.session_state.chain is None:
        st.warning("Please enter a valid video ID.")
        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query,
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            answer = st.session_state.chain.invoke(query)

            st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )