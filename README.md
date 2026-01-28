# Endee Semantic Search Project

## Project Overview
This project demonstrates a simple semantic search system using **document embeddings** and **cosine similarity**.  
It is built for the Endee Internship Evaluation, showcasing a workflow for vector-based search.

Key features:
- Load documents from a folder
- Generate embeddings using `sentence-transformers`
- Compute similarity between a query and documents
- Return top matching documents

## System Design
1. **Document Ingestion**: Read documents from `data/documents/`
2. **Embedding Generation**: Use `all-MiniLM-L6-v2` model from `sentence-transformers`
3. **Similarity Search**: Compute cosine similarity between query and document embeddings
4. **Result Retrieval**: Return top matching documents ranked by similarity

*Note*: Currently, embeddings are computed locally; integration with Endee vector DB is simulated.

## Setup Instructions

1. Clone the repository:
```bash
git clone <your-github-repo-url>
cd endee-semantic-search
