import streamlit as st
from ytchatbot import build_chain

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
)

st.title("🎥 YouTube RAG Chatbot")

video_id = st.text_input(
    "Enter YouTube Video ID",
    placeholder="Gfr50f6ZBvo",
)

if video_id:
    st.video(f"https://www.youtube.com/watch?v={video_id}")

if "chain" not in st.session_state:
    st.session_state.chain = None
    st.session_state.video = None

if video_id and st.session_state.video != video_id:
    with st.spinner("Processing video..."):
        st.session_state.chain = build_chain(video_id)
        st.session_state.video = video_id

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question about the video")

if query:

    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = st.session_state.chain.invoke(query)
            st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )