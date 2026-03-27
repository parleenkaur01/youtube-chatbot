from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_chain(retriever):
    try:
        llm = ChatOpenAI(model="gpt-4o-mini")

        prompt = ChatPromptTemplate.from_template("""
        You are a helpful assistant.

        Answer only from the context below.
        If the answer is not in the context, say "I don't know".

        Question:
        {question}

        Context:
        {context}
        """)

        parallel_chain = RunnableParallel(
            question=RunnablePassthrough(),
            context=retriever | RunnableLambda(format_docs)
        )

        final_chain = parallel_chain | prompt | llm | StrOutputParser()
        return final_chain

    except Exception as e:
        print(f"Error creating chain: {e}")
        return None