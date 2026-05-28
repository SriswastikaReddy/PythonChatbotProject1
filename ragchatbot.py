import os
import pdfplumber
import streamlit as st
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api_key_env = os.getenv("GOOGLE_API_KEY")
# main big title on your web page
st.header("My First Chatbot 🚀")

# This builds a neat side panel on the left side of your web screen
with st.sidebar:
    st.title("Your Documents")

    #drag-and-drop box that accepts PDF files
    file = st.file_uploader(
        "Upload a PDF file and start asking questions",
        type="pdf"
    )

#Extract contents from the pdf and chunk it
if file is not None:
    #Extarct text from it
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    #st.write(text)

    #split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators = ["\n\n","\n", ".", " ", ""],
        chunk_size = 1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    #st.write(chunks)
    # 1. Initialize the free Google Embedding tool
    # We use 'gemini-embedding-001', which is Google's modern, free embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    api_key=api_key_env

    # 2. Convert text chunks to coordinates and save them to the FAISS Vector Database
    vector_store = FAISS.from_texts(chunks, embeddings)

    # Visual divider
    st.divider()

    # Let's show a success message on the web screen so we know it worked!
    #st.success("Vector Database Built Successfully!")

    #get user question
    user_question = st.text_input("type your question")

    #generate answer
    #question -> embeddings -> similiarity search -> result to llm -> response(chain)
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])


    # Using MMR (Maximal Marginal Relevance) to get diverse chunks! Great choice.
    retriever = vector_store.as_retriever(
        search_type = "mmr",
        search_kwargs = {"k":4}
    )


    #define  the LLM and prompts
    llm =   ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        api_key=api_key_env
    )

    #provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    #what color is apple - 555652559871
    #red, green, yellow - 555652369872, 558966755, 58947896559
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    if user_question:
        response = chain.invoke(user_question)
        st.write(response)
