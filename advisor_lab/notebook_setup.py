"""第七至十章共用的模型、行情工具与文档检索配置。"""
import os
from functools import partial

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from .ch02_profile import create_model
from .ch03_memory import chat
from .ch04_tools import create_tool_agent
from .ch06_rag import build_fundamental_chain, load_corpus, split_corpus


def prepare_analysis():
    load_dotenv()
    model = create_model()
    tool_agent = create_tool_agent(model)
    chat_v3 = partial(chat, agent=tool_agent)
    embeddings = OpenAIEmbeddings(
        api_key=os.environ["EMBEDDING_API_KEY"],
        base_url=os.environ["EMBEDDING_BASE_URL"],
        model=os.environ["EMBEDDING_MODEL"],
        check_embedding_ctx_length=False,
    )
    index = FAISS.from_documents(split_corpus(load_corpus()), embeddings)
    retriever = index.as_retriever(search_kwargs={"k": 3})
    fundamental_chain = build_fundamental_chain(model, retriever)
    return model, tool_agent, chat_v3, fundamental_chain
