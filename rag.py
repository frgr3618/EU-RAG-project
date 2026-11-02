import chromadb
import requests

query = "what is the average time of delivery?"
lang = "en"

#connect to the db
client = chromadb.PersistentClient(path="/home/grassinf/EU-RAG-proj/chroma_db")
#get the collection (the table)
collection = client.get_collection(name="eu_consumer_rights", embedding_function=None)


#embed question
url = "http://localhost:11434/api/embed"
order = {"model": "bge-m3", "input": query}
reply_question = requests.post(url, json=order)
reply_json = reply_question.json()
question_vector = reply_json["embeddings"][0]

#RETRIEVE
#search the database and find the 3 most likely matches according to lang
result = collection.query(query_embeddings=[question_vector], n_results=3, where={"lang":lang})
#take three most likely chunks and give them as prompt to llama

#AUGMENT
output = result["documents"][0]
context = "\n---\n".join(output)
prompt = f"""Answer the question using only the context below.
Answer in the same language as the question.

Context:
{context}

Question: {query}
Answer:"""

#GENERATE
#same call to the model as in baseline, just my new prompt given the retrieved most likely chunks
url = "http://localhost:11434/api/generate"
order = {"model": "llama3.2:1b", "prompt": prompt, "stream": False} 
reply = requests.post(url, json=order)
data = reply.json()
print(data["response"]) #print the value of rhe key u want from the json

#check chunk number and its score before the generation
for ids, distance in zip(result["ids"][0], result["distances"][0]):
    print(ids, distance) #chunk number and its score