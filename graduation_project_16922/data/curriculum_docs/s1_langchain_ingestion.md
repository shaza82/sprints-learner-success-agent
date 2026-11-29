# Sprint 1 - Loading, chunking and vectorizing course material

A retrieval pipeline always starts with documents. In LangChain a loader turns a file on disk into Document objects that carry two things: page_content, the raw text, and metadata, a dictionary that remembers where the text came from. Keeping the source name and the chunk number in metadata is what lets an agent cite the lesson that produced an answer.

Large documents cannot be embedded as a single unit because an embedding model compresses the whole passage into one vector and loses detail. The standard answer is chunking. A text splitter cuts each document into windows of a fixed token budget. At Sprints the agreed setting is 500 tokens per chunk with a 50 token overlap. The overlap repeats the tail of one chunk at the head of the next so a sentence that straddles a boundary is still retrievable from either side.

After chunking, every chunk is embedded and written to a vector store. ChromaDB is the store used in the bootcamp: a collection holds ids, documents, metadata and embeddings, and a query returns the nearest chunks with their distances. Because the orchestrator must never hang, retrieval is timed and the contract is a response within one second.

Practical checklist for ingestion: load every markdown file, attach the file name as metadata, split with the 500/50 rule, assign stable ids such as source-chunk-index so that re-running the pipeline updates rather than duplicates, and print how many chunks were stored.
