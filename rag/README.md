# RAG scaffolding

`rag.py` is a dependency-free BM25 retriever over a project's source. It is a working baseline,
not a vector-search system. It skips `.env`, keys and credential-looking files, and wraps results
as untrusted data to reduce prompt-injection from repo content.

```bash
python rag/rag.py index /path/to/project --index .rag_index.json
python rag/rag.py prompt "where do we validate uploads?" -k 6 > ctx.txt   # prepend to the user message
```

Upgrade path: replace `tokens()`/BM25 with embeddings (sentence-transformers + FAISS), keep the chunk
format `{path,start,text}` so `prompt` output is unchanged.
