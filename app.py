from langchain_pinecone.vectorstores import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from src.helper import download_hugging_face_embeddings
import chainlit as cl
import os
from src.prompt import *


embeddings=download_hugging_face_embeddings()

PINECONE_API_KEY = "pcsk_3TMG3q_KZmsfJu3U8zU3zwfmG3HhiiSp46F6fXsTTPkRmxZp7EmyJnFuty33dpDirZzDHE"
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

index_name = "medicalbot-new4"



docsearch=PineconeVectorStore.from_existing_index(index_name=index_name,embedding=embeddings)
retreiver=docsearch.as_retriever(search_type='similarity',search_kwags={'k':3})
llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=0, max_tokens=2000,google_api_key="AIzaSyBcORDbYr9s5uP2Q-7_ni2L68F9ysyBm6Y")

prompt=ChatPromptTemplate.from_messages([("system", system_prompt),
        ("human", "{input}")])

question_answer_chain=create_stuff_documents_chain(llm,prompt)

rag_chain=create_retrieval_chain(retreiver,question_answer_chain)

@cl.on_chat_start
async def start():
    # This runs when a user opens the web page
    await cl.Message(content="Welcome to the Medical Bot! How can I help you today?").send()
    # Store the chain in the user session for multi-user support
    cl.user_session.set("rag_chain", rag_chain)

@cl.on_message
async def main(message: cl.Message):
    # This runs every time a user sends a message
    chain = cl.user_session.get("rag_chain")
    
    # Run the chain
    res = await chain.ainvoke({"input": message.content})
    answer = res["answer"]
    
    # Send the answer back to the UI
    await cl.Message(content=answer).send()