from langchain_pinecone.vectorstores import PineconeVectorStore
from aiogram import Bot, Dispatcher, executor, types
import os
import sys
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from src.helper import download_hugging_face_embeddings,get_current_time_info
import chainlit as cl
import os
from src.prompt import *


BOT_API_KEY= "8186249946:AAEYyq1Hcu8VB-fleXf2WM51AwG6KiCjCh4"
os.environ["BOT_API_KEY"] = BOT_API_KEY

bot = Bot(token=BOT_API_KEY)
dispatcher = Dispatcher(bot)

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"



embeddings=download_hugging_face_embeddings()

PINECONE_API_KEY = "pcsk_3TMG3q_KZmsfJu3U8zU3zwfmG3HhiiSp46F6fXsTTPkRmxZp7EmyJnFuty33dpDirZzDHE"
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

index_name = "medicalbot-new4"



docsearch=PineconeVectorStore.from_existing_index(index_name=index_name,embedding=embeddings)
retreiver=docsearch.as_retriever(search_type='similarity',search_kwags={'k':3})
llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=0, max_tokens=2000,google_api_key="AIzaSyBcORDbYr9s5uP2Q-7_ni2L68F9ysyBm6Y")

prompt=ChatPromptTemplate.from_messages([("system", system_prompt),MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")])

question_answer_chain=create_stuff_documents_chain(llm,prompt)

rag_chain=create_retrieval_chain(retreiver,question_answer_chain)


class SessionMemory:
    def __init__(self):
        # Stores history as a list of LangChain Message objects
        self.chat_history = []

memory = SessionMemory()

# 2. UPDATED CHAT HANDLER
@dispatcher.message_handler()
async def medical_chat(message: types.Message):
    print(f">>> USER: {message.text}")
    time_str, greet_type = get_current_time_info()
    
    # Show typing status
    await bot.send_chat_action(message.chat.id, "typing")

    # INVOKE RAG CHAIN WITH HISTORY
    # We pass 'chat_history' so the LLM knows what was said before
    res = await rag_chain.ainvoke({
        "input": message.text,
        "chat_history": memory.chat_history,
        "current_time": time_str,  # Matches {current_time} in prompt
        "greeting": greet_type      # Matches {greeting} in prompt
    })
    
    answer = res["answer"]
    
    # 3. UPDATE HISTORY
    # Save the current exchange so the NEXT question knows about it
    memory.chat_history.append(HumanMessage(content=message.text))
    memory.chat_history.append(AIMessage(content=answer))

    # Keep only the last 5-6 messages to save "tokens" (optional but recommended)
    if len(memory.chat_history) > 10:
        memory.chat_history = memory.chat_history[-10:]

    print(f">>> BOT: {answer}")
    await message.reply(answer)

# 4. CLEAR COMMAND
@dispatcher.message_handler(commands=['clear'])
async def clear(message: types.Message):
    memory.chat_history = []
    await message.reply("Memory cleared! What is your new medical question?")


if __name__ == "__main__":
    executor.start_polling(dispatcher, skip_updates=False)

