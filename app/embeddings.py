from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from transcript import get_chunks

load_dotenv()

def create_retriever(video_id):
    chunks = get_chunks(video_id)

    if not chunks:
        return None

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    persist_dir = f"data/vectorstore/{video_id}"

    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory= persist_dir
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    return retriever