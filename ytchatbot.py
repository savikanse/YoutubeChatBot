from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.output_parsers import StrOutputParser

# ---------------- Models ---------------- #

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatOllama(model="llama3.2:1b")

CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)


def load_vectorstore(video_id: str):

    cache_path = CACHE_DIR / video_id

    # Load cached FAISS index
    if cache_path.exists():
        print("Loading cached vector store...")
        return FAISS.load_local(
            str(cache_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    print("Creating vector store...")

    transcript = YouTubeTranscriptApi.get_transcript(video_id)

    transcript_text = " ".join(
        chunk["text"] for chunk in transcript
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    docs = splitter.create_documents([transcript_text])

    vectorstore = FAISS.from_documents(
        docs,
        embeddings,
    )

    vectorstore.save_local(str(cache_path))

    print("Vector store cached.")

    return vectorstore


def build_chain(vectorstore):

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    prompt = PromptTemplate(
        template="""
You are a helpful assistant. Answer ONLY using the context below.
If the answer cannot be found in the transcript,
say "I couldn't find that information in the video."
Context:
{context}
Question:
{question}
""",
        input_variables=["context", "question"],
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
