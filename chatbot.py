import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI

OPENAI_API_KEY = "123"

st.header("Raju's Chatbot Interface")

with st.sidebar:
    st.title("Upload Documents")
    file = st.file_uploader("Upload your documents here", type="pdf")

# Extract text from the uploaded PDF
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    # st.write(text)
    text_splitter = RecursiveCharacterTextSplitter(
        separators="\n", chunk_size=1000, chunk_overlap=150, length_function=len
    )
    chunks = text_splitter.split_text(text)
    # st.write(chunks)

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    print(embeddings)

    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    print(vector_store)

    user_question = st.text_input("Ask a question about your document:")

    if user_question:
        match = vector_store.similarity_search(user_question)
        llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            temperature=0,
            model_name="gpt-3.5-turbo",
            max_tokens=500,
        )
        chain = load_qa_chain(llm, chain_type="stuff")
        response = chain.run(question=user_question, input_documents=match)
        st.write(response)
