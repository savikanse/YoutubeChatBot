#!/usr/bin/env python
# coding: utf-8

# In[2]:



# In[3]:


from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, RequestBlocked

video_id = "Gfr50f6ZBvo" # only the ID, not full URL

# 1. Instantiate the API client
ytt_api = YouTubeTranscriptApi()

# 2. Use fetch() and append .to_raw_data() to get the familiar list of dicts
transcript_list = ytt_api.fetch(video_id, languages=["en"]).to_raw_data()

# Flatten it to plain text
transcript_text = " ".join(chunk["text"] for chunk in transcript_list)
print(transcript_text)


# In[4]:



# In[5]:


from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate


# In[6]:


transcript = " ".join(chunk["text"] for chunk in transcript_list)


# In[7]:


splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])


# In[8]:


# In[10]:


# In[13]:


from langchain_huggingface import HuggingFaceEmbeddings

# Initialize the model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# In[14]:


vector_store = FAISS.from_documents(chunks, embeddings)


# In[15]:


retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# In[16]:


query='''what is deepmind?'''


# In[17]:




# In[18]:



# In[19]:


prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)


# In[20]:


question          = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs    = retriever.invoke(question)


# In[21]:


context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)


# In[22]:


final_prompt = prompt.invoke({"context": context_text, "question": question})


# In[24]:


# In[28]:


from langchain_ollama import ChatOllama

# Initialize the free local model
llm = ChatOllama(model="llama3.2")

# Use it exactly like OpenAI
response = llm.invoke("Write a python function to reverse a string.")
print(response.content)


# In[29]:


answer = llm.invoke(final_prompt)
print(answer.content)


# In[30]:


from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# In[31]:


def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text


# In[32]:


parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})


# In[33]:


parallel_chain.invoke('who is Demis')


# In[34]:


parser = StrOutputParser()


# In[35]:


main_chain = parallel_chain | prompt | llm | parser


# In[36]:


def build_chain(video_id):
    transcript_list = (
        YouTubeTranscriptApi()
        .fetch(video_id)
        .to_raw_data()
    )

    transcript = " ".join(
        chunk["text"] for chunk in transcript_list
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    docs = splitter.create_documents([transcript])

    vectorstore = FAISS.from_documents(docs, embeddings)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    prompt = PromptTemplate(
        template="""
You are a helpful assistant.

Answer ONLY from the transcript below.
If the answer is not present, say you don't know.

Transcript:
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


# In[ ]:




