from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

DATA_DIR = Path('policies')
CHROMA_DIR = Path('chroma_db')
COLLECTION_NAME = "policy_docs"

# why loading - it will load and give langchain document format - with which we can perform langchain operation
loader = DirectoryLoader(
    path=DATA_DIR,
    glob="*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding" : "utf-8"}
)

docs = loader.load()

print(f"Loaded {len(docs)} documents.")

# step - split chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 80,
    add_start_index=True
)

chunks = text_splitter.split_documents(docs)

print(f"Original documents: {len(docs)}")
print(f"Generated chunks: {len(chunks)}")


# step 3 - create embeddings
embedding_model = 'text-embedding-3-small' # small embedding model form open AI

embeddings = OpenAIEmbeddings(model=embedding_model) # initialize model

# after embedding we store in vector db - can we do both parallel? yes

# step 4 - store these embeddings into chroma db

#create chrom db store (also called as vector store)
chroma_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)

ids = chroma_store.add_documents(documents=chunks)

print("Ingested data successfully in Chroma DB")
