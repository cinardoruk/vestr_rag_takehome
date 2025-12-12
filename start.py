from datasets import load_from_disk

# chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

# embedding and storing into vector db
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm

# grab all the vars from .env
from dotenv import load_dotenv
import os

load_dotenv()


# load the data
dataset_dict = load_from_disk("./data/cnn_dailymail")
# DatasetDict({
#     train: Dataset({
#         features: ['article', 'highlights', 'id'],
#         num_rows: 287113
#     })
#     validation: Dataset({
#         features: ['article', 'highlights', 'id'],
#         num_rows: 13368
#     })
#     test: Dataset({
#         features: ['article', 'highlights', 'id'],
#         num_rows: 11490
#     })
# })

# we'll use the training Dataset
# ds = dataset_dict["train"]
ds = dataset_dict["train"].select(range(5000))

# PROCESS DATA AND STORE IT IN A VECTOR DATABASE

## CHUNKING THE DATA

# this will split text -> paragraph -> sentence -> word. chunk size is number of chars
# the default delimiter chars are \n\n, \n, " ", ""
splitter = RecursiveCharacterTextSplitter(
    chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
    chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
    separators=["\n\n", "\n", ". ", " ", ""],
)


# a function to do the chunking
def chunk_article(row, output_list, splitter: RecursiveCharacterTextSplitter):
    # use the splitter
    split_text = splitter.split_text(row["article"])

    for i, chunk in enumerate(split_text):
        output_list.append(
            {
                "text": chunk,
                "metadata": {
                    "source": row["id"],
                    "chunk_id": i,
                    "highlights": row["highlights"],
                },
            }
        )


# a data structure to hold chunks
chunks = []

for row in ds:
    chunk_article(row, chunks, splitter)

print(f"dataset rows:{len(ds)}\n chunks:{len(chunks)}")

## EMBEDDING AND STORING THE CHUNKS

print(f"chunks to index: {len(chunks)}")

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

texts = [c["text"] for c in chunks]
metadatas = [c["metadata"] for c in chunks]

batch_size = 100
vectorstore = None

print("Indexing chunks into ChromaDB...")
for i in tqdm(range(0, len(texts), batch_size)):
    batch_texts = texts[i : i + batch_size]
    batch_metadatas = metadatas[i : i + batch_size]

    if vectorstore is None:
        # create vectorstore with the first batch
        vectorstore = Chroma.from_texts(
            texts=batch_texts,
            embedding=embeddings,
            metadatas=batch_metadatas,
            persist_directory="./chroma_db",
        )
    else:
        # add to it
        vectorstore.add_texts(texts=batch_texts, metadatas=batch_metadatas)

print(f"✓ Indexed {len(chunks)} chunks!")
