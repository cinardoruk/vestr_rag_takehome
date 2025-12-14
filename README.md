

basic setup


install ollama and pull models

install uv

create venv and install requirements

'''
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
'''

download dataset


run program

References

general rag papers
https://arxiv.org/abs/2407.01219

chromadb
https://docs.trychroma.com/docs/overview/getting-started

hybrid indexing and retrieval
https://www.chitika.com/hybrid-retrieval-rag/
https://weaviate.io/blog/hybrid-search-explained

bm25 for keyword indexing and search
https://medium.com/@kimdoil1211/bm25-for-developers-a-guide-to-smarter-keyword-search-e6d83e8c8c8c

a different bm25 library
https://huggingface.co/blog/xhluca/bm25s

tokenizer to use with
https://github.com/huggingface/tokenizers
