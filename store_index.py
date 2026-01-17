from src.helper import load_pdf_folder,split_data,download_hugging_face_embeddings
from pinecone.grpc import PineconeGRPC as Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone.vectorstores import PineconeVectorStore
import os

MY_KEY = "pcsk_3TMG3q_KZmsfJu3U8zU3zwfmG3HhiiSp46F6fXsTTPkRmxZp7EmyJnFuty33dpDirZzDHE"
os.environ["PINECONE_API_KEY"] = MY_KEY


extracted_data=load_pdf_folder('DATA/')
text_chunks=split_data(extracted_data)
embeddings=download_hugging_face_embeddings()


pc=Pinecone(api_key=MY_KEY)

index_name = "medicalbot-new4"


pc.create_index(
    name=index_name,
    dimension=384, 
    metric="cosine", 
    spec=ServerlessSpec(
        cloud="aws", 
        region="us-east-1"
    ) 
)

doc_search=PineconeVectorStore.from_documents(documents=text_chunks,
                                              index_name=index_name,
                                              embedding=embeddings,
                                              pinecone_api_key=MY_KEY)
