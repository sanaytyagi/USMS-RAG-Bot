from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from .create_database import get_embedding_function
from FlagEmbedding import FlagReranker
import argparse
import time

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:
{context}

Answer the question based on the above context: {question}

Do not leave out any crucial information. Be detailed enough so that the user's query is answered in a satisfactory way.
Do not reference "UNCONTROLLED COPY WHEN PRINTED" in your response."
Refuse to answer any question that is unrelated to the marine ship manual that is provided in the context.
Ensure that when you are answering the question, you do not just highlight where in the context you found the information, but rather, you synthesize a response based on the context.

Do not just copy and paste sentences from the context, but rather, rephrase them in your own words. Fix any grammatical errors/spelling mistakes you notice in the context.

Do not tell the user the specifics on what you are doing (i.e: "To provide a more detailed answer, I would like to synthesize the information based on the context"),
but rather, just provide the answer to the user's query, using whatever method you see fit, but gravitating more towards synthesizing the information based on the context.

If the query is too short or does not make sense for you, do not guess as to what it may be, just tell the user: "Could not retrieve any information about your query" as the entire response,
and nothing else (no explanations before or after).
However, if you output a response, do not add on to it with "Could not retrieve any information about your query".

When writing the answer:
- Do NOT include phrases like "Based on the provided context", "I will attempt to", "According to the context", or any similar hedging/meta statements.
- Do NOT mention that you are generating, attempting, or trying to answer.
- Respond directly and confidently with the synthesized information.
- Write in a clear, explanatory style, as if you are directly informing the user.

IMPORTANT:
- If the question has **no clear relation** to the provided context, or the context does not contain information that directly answers the question, you must NOT invent, speculate, or infer unrelated details.
- Do not include outside knowledge, assumptions, or unrelated facts, even if you think they might be helpful.
- In such cases, always respond with exactly:
"Could not retrieve any information about your query"
"""

embedding_function = get_embedding_function()
db = Chroma(persist_directory = CHROMA_PATH, embedding_function=embedding_function)
reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)

def query_rag(query_text:str):

    # parser = argparse.ArgumentParser()
    # parser.add_argument("query_text", type=str, help="The query text.")
    # args = parser.parse_args()
    # query_text = args.query_text
    start = time.time()
    # embeddedQuery = embedding_function.embed_query(query_text)
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    print("Retrieval time: ", time.time() - start)
    if len(results) == 0 or results[0][1] < .6:
        response = "Could not retrieve any information about your query"
        return {"response": response, "sources": []}
    
    tooShort = len(query_text.strip().split()) <= 1

    if(tooShort):
        response = "Could not retrieve any information about your query"
        return {"response": response, "sources": []}

    #Reranking system (adds extra time to response)    
    # start = time.time()
    # docs = [d for d, _ in results]
    # print([doc.metadata['id'] for doc in docs])
    # pairs = [[query_text, doc.page_content] for doc in docs]
    # scores = reranker.compute_score(pairs, normalize=False)
    # print("Reranked successfully!!!")
    # sortedScores = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    # print([doc.metadata['id'] for doc, _ in sortedScores])
    # print("Rerank time: ", time.time() - start)

    # context_text = "\n\n--\n\n".join([d.page_content for d, _score in sortedScores[:3]])
    
    context_text = "\n\n--\n\n".join(d.page_content for d, _score in results)



    #Converts the prompt into a LangChain prompt object, passing in the context and the question asked by the user
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)

    #Uses the open source llama 3.2  
    model = ChatOpenAI(
        model = "llama3.2:1b-instruct-q6_K",
        openai_api_base = "http://localhost:11434/v1",
        openai_api_key="ollama",
        temperature = 0.2 #low temp = grounded answers
    )
    start = time.time()
    aiResponse = model.invoke(prompt)
    response_text = aiResponse.content
    print("Model time: ", time.time() - start)
    sources = [doc.metadata.get("source", None) for doc, _score in results]

    return {"response": response_text, "sources": sources}

# if __name__ == "__main__":
#     query_rag()