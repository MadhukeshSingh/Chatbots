from itertools import chain
import pandas as pd
from langchain.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# -----------------------------
# Load and preprocess CSV
# -----------------------------
df = pd.read_csv("personality.csv")
df.drop(df.columns[0], axis=1, inplace=True)
df = df.dropna(subset=["Persona", "chat"])
df["content"] = df.apply(lambda x: f"Persona: {x['Persona']}\nChat: {x['chat']}", axis=1)

# -----------------------------
# Create Documents
# -----------------------------
docs = [Document(page_content=row["content"], metadata={"persona": row["Persona"]}) for _, row in df.iterrows()]

# -----------------------------
# Split Documents
# -----------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = splitter.split_documents(docs)

# -----------------------------
# Create / Load FAISS Index
# -----------------------------
# -----------------------------
# Create / Load FAISS Index
# -----------------------------
index_path = "faiss_index"
if os.path.exists(index_path):
    # Allow deserialization since this is your own index
    vectorstore = FAISS.load_local(index_path, OpenAIEmbeddings(), allow_dangerous_deserialization=True)
else:
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    vectorstore.save_local(index_path)


# -----------------------------
# Setup QA Chain
# -----------------------------
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# -----------------------------
# Query Function
# -----------------------------
def ask_question(query: str):
    result = qa_chain({"query": query})
    return {"answer": result["result"], "sources": [doc.page_content for doc in result["source_documents"]]}
