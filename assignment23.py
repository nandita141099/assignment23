import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

load_dotenv()

print("Assignment 23")


# Task 1 : OpenAI Setup


print("\nTask 1 : OpenAI Setup")

api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:

    print("OpenAI API Key not found.")

else:

    print("API Key Loaded Successfully.")



# Task 2 : Simple Prompt


print("\nTask 2 : Simple Prompt")

if api_key:

    llm = ChatOpenAI(

        model="gpt-4.1-mini",

        temperature=0

    )

    question = "What is Retrieval Augmented Generation?"

    response = llm.invoke(question)

    print()

    print("Question")

    print(question)

    print()

    print("Response")

    print(response.content)

else:

    print("Skipping because API Key is missing.")
from langchain_community.retrievers import WikipediaRetriever
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter


# Task 2 : Wikipedia Retriever


print("\nTask 2 : Wikipedia Retriever")

retriever = WikipediaRetriever(

    top_k_results=2,

    lang="en"

)

documents = retriever.invoke("Artificial Intelligence")

print()

print("Number of Documents")

print(len(documents))

print()

print("First Document")

print(documents[0].page_content[:500])




# Task 3 : Vector Store Retriever


print("\nTask 3 : Vector Store Retriever")

splitter = RecursiveCharacterTextSplitter(

    chunk_size=500,

    chunk_overlap=50

)

chunks = splitter.split_documents(documents)

print()

print("Number of Chunks")

print(len(chunks))

# Using HuggingFace embeddings (free)

embedding_model = HuggingFaceEmbeddings(

    model_name="sentence-transformers/all-MiniLM-L6-v2"

)

print()

print("Creating FAISS Vector Store")

vectorstore = FAISS.from_documents(

    chunks,

    embedding_model

)

print("Vector Store Created")

query = "What is Artificial Intelligence?"

results = vectorstore.similarity_search(

    query,

    k=3

)

print()

print("Retrieved Documents")

for i, doc in enumerate(results):

    print()

    print("Result", i+1)

    print(doc.page_content[:300])

from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor


# Task 4 : MMR Retriever


print("\nTask 4 : MMR Retriever")

mmr_results = vectorstore.max_marginal_relevance_search(

    "What is Artificial Intelligence?",

    k=3

)

print()

print("MMR Results")

for i, doc in enumerate(mmr_results):

    print()

    print("Result", i + 1)

    print(doc.page_content[:300])

print()

print("Observation")

print("MMR returns relevant documents while reducing duplicate information.")



# Task 5 : Multi Query Retriever


print("\nTask 5 : Multi Query Retriever")

if api_key:

    multi_query = MultiQueryRetriever.from_llm(

        retriever=vectorstore.as_retriever(),

        llm=llm

    )

    docs = multi_query.invoke(

        "Explain Artificial Intelligence"

    )

    print()

    print("Retrieved Documents")

    print(len(docs))

    print()

    print(docs[0].page_content[:300])

else:

    print("Skipping because OpenAI API key is missing.")



# Task 6 : Contextual Compression Retriever


print("\nTask 6 : Contextual Compression Retriever")

if api_key:

    compressor = LLMChainExtractor.from_llm(llm)

    compression_retriever = ContextualCompressionRetriever(

        base_compressor=compressor,

        base_retriever=vectorstore.as_retriever()

    )

    compressed_docs = compression_retriever.invoke(

        "Explain Artificial Intelligence"

    )

    print()

    print("Compressed Results")

    print(len(compressed_docs))

    print()

    print(compressed_docs[0].page_content)

else:

    print("Skipping because OpenAI API key is missing.")

from youtube_transcript_api import YouTubeTranscriptApi

print("\nTask 7 : YouTube Transcript")

video_id = "zRuCpMKajZk"    

try:

    transcript = YouTubeTranscriptApi.get_transcript(video_id)

    text = ""

    for line in transcript:

        text = text + " " + line["text"]

    print("Transcript Loaded")

    print()

    print(text[:500])

except Exception as e:

    print(e)

from langchain_core.documents import Document

print("\nTask 8 : YouTube Vector Store")

youtube_doc = Document(

    page_content=text

)

youtube_chunks = splitter.split_documents(

    [youtube_doc]

)

youtube_db = FAISS.from_documents(

    youtube_chunks,

    embedding_model

)

print()

print("Vector Store Created")

print("Chunks")

print(len(youtube_chunks))

print("\nTask 9 : YouTube RAG Chatbot")

def ask_video(question):

    docs = youtube_db.similarity_search(

        question,

        k=3

    )

    context = ""

    for doc in docs:

        context = context + "\n" + doc.page_content

    prompt = f"""

Use only the context below.

Context

{context}

Question

{question}

"""

    answer = llm.invoke(prompt)

    print()

    print("Question")

    print(question)

    print()

    print("Answer")

    print(answer.content)

print("\nTask 10 : Testing")

ask_video("What is this video about?")

ask_video("What are the important topics discussed?")

ask_video("Who is the speaker?")

ask_video("Give a short summary.")

ask_video("What can I learn from this video?")

print("\nTask 11")

print()

print("1. Retriever based RAG searches external knowledge before generating an answer.")

print()

print("2. Vector stores keep embeddings and make similarity search much faster.")

print()

print("3. MMR improves diversity by avoiding very similar retrieved documents.")

print()

print("4. MultiQuery Retriever creates different versions of the same query to improve retrieval.")

print()

print("5. Contextual Compression removes unnecessary information and keeps only relevant content.")