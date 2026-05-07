# 1. Import Library
 
from langchain_community.document_loaders import DirectoryLoader, CSVLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

import os
 
from dotenv import load_dotenv
 
import warnings

warnings.filterwarnings("ignore")
 
load_dotenv()
 
def build_index():

        # 2. Load JSON File from Data Directory & Create Document

        loader = DirectoryLoader(path='./data', glob='**/*.csv', loader_cls=CSVLoader)

        ecomm_docs = loader.load()

        # 3. RecursiveCharacter Text Splitter

        recursive_splitter = RecursiveCharacterTextSplitter(chunk_size = 300, chunk_overlap = 50,separators=["\n\n", "\n", " ", "", ".",",", ";"])

        recursive_tokens = recursive_splitter.split_documents(ecomm_docs)

        # 4. Create embeddings using HFEmbeddings

        hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # 5. Create Vector Store

        vector_ecomm = FAISS.from_documents(documents = recursive_tokens, embedding=hf_embeddings)

        # persist the vector store

        vector_ecomm.save_local("vector_ecomm")

        print("FAISS vector_ecomm created successfully!")
 
if __name__ == "__main__":

        build_index()

 