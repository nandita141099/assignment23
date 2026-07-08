# Assignment 23

## Objective

The objective of this assignment was to understand Retrieval-Augmented Generation (RAG) using LangChain.

---

## Tasks Completed

- OpenAI Setup
- Wikipedia Retriever
- Vector Store Retriever
- MMR Retriever
- MultiQuery Retriever
- Contextual Compression Retriever
- YouTube Transcript Loader
- YouTube Vector Store
- YouTube RAG Chatbot
- Conceptual Questions

---

## Project Structure

Assignment23/

assignment23.py

README.md

requirements.txt

.env

data/

notes.txt

students.csv

sample.pdf

---

## OpenAI API Key

For this assignment, I created an OpenAI API key.

The key is stored locally in a `.env` file and loaded using environment variables.

For security reasons, the `.env` file has not been uploaded to GitHub.

To run the project create a `.env` file and add

OPENAI_API_KEY=your_openai_api_key

---

## Libraries Used

- LangChain
- OpenAI
- FAISS
- HuggingFace
- YouTube Transcript API
- Wikipedia

---

## What I Learned

In this assignment I learned how Retrieval-Augmented Generation retrieves relevant information before sending it to the language model.

I also understood different retrievers such as MMR, MultiQuery Retriever and Contextual Compression Retriever.

Finally, I built a simple chatbot that answers questions using a YouTube transcript.

---

## Conclusion

This assignment helped me understand the complete retrieval pipeline used in modern RAG applications.