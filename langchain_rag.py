from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.tools import tool

# ── LCEL pipe chains ──────────────────────────────────────
llm    = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Vaultryn's safety assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
chain = prompt | llm | StrOutputParser()

chain.invoke({"input": "...", "history": []})
async for chunk in chain.astream({"input": "...", "history": []}):
    print(chunk, end="", flush=True)
chain.batch([{"input": q} for q in questions], config={"max_concurrency": 5})

# ── RAG pipeline ─────────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma")
retriever = vectorstore.as_retriever(
    search_type="mmr",               # maximal marginal relevance = diversity
    search_kwargs={"k": 4, "fetch_k": 20}
)

rag_chain = (
    {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
     "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_template("Context:\n{context}\n\nQ: {question}\nA:")
    | llm | StrOutputParser()
)
answer = rag_chain.invoke("How do I activate SOS?")

# ── Tool-calling agents ───────────────────────────────────
@tool
def get_user_location(user_id: str) -> str:
    return fetch_location_from_db(user_id)

from langchain.agents import create_tool_calling_agent, AgentExecutor
agent = create_tool_calling_agent(llm, [get_user_location], prompt)
executor = AgentExecutor(agent=agent, tools=[get_user_location], verbose=True, max_iterations=5)
executor.invoke({"input": "Where is user 42?"})