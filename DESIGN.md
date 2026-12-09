# Design Doc
  
## User Story

I have 550+ notes in Apple Notes, including product manuals, trip itineraries, health appointments, career goals, etc. I also have 4,500+ journal entries in Day One, where I write about what happened that day or how I felt about a particular situation. I want to query my Notes or Journals for things I often look up myself, like checking a gym PR or remembering a conversation with a friend. Because the information is personal, I want it to remain on my machine. Privacy and accuracy are most important to me, followed by how quickly I get an answer.
  
## Design

I built a fully local RAG pipeline that reads documents from a folder of Markdown files (such as Obsidian or Apple Notes exports) or from Day One’s MCP server. The only things written are the index and opt-in ratings for each answer.

I tuned in stages (index, then ranking, then generation over 14 prompts), and kept the simpler option on a tie. The exact final configuration is as follows:

| Parameter | Pick | Also Tested |
| ------------------------ | ---------- | ----------------------------------------------------------- |
| Embedding model | bge-small | bge-base, MiniLM-L6, Qwen3-Embedding-0.6B, EmbeddingGemma 2 |
| Chunk size | 150 tokens | 250, 400 |
| Search method | Dense | Hybrid, BM25 (± stemming) |
| Re-ranker/Cross-encoder | Off | bge-reranker-base, Qwen3-Reranker-0.6B |
| Passages sent to model | 10 | 20 |
| Reply LLM | gemma4:e4b | lfm3:1.7b, qwen3.5:4b, qwen3.5:9b |
| Judge LLM | gemma4:12b | |  
  
Code runs the pipeline for every question; the models make single structured decisions. The full path for querying Day One entries is shown below:
![pipeline-pretty.png](Attachments/7E5D776D-2A8C-4768-AFC1-A610F1A6A8B1.png)  
  
Step 2 narrows the journal to a smaller set of entries before RAG. Date rules (regex) and a local model that names the person or thing asked about pick the entries; dense search then ranks passages within them.

The 'rare-word' bonus in Step 3 helps with finding names and places. Dense embeddings handle those poorly, so I added a small bonus for words that appear in <1% of chunks in each scored chunk before ranking.
  
Step 3 also 'categorizes' each question, which dictates which prompt the answerer uses. Fact and list questions get the best note whole (up to 2,000 tokens); all questions get the top 10 excerpts.

| Category | What the question asks for | Answer prompt |
| ---------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| Fact | One specific detail: a number, name, date, place or amount | Under 25 words |
| Pick | One item among several: the latest, first or best | Under 25 words |
| List | Several items that belong together | List (every item, one per line, no word limit) |
| Multi-note | An answer combining notes from different times: a comparison, a change over time, how often | Up to 5 sentences |
| Opinion | What the person thought, felt, preferred or concluded | Up to 5 sentences |
  
## Evaluation

I handwrote 74 questions from my notes and used a local LLM to generate 60. I then split the set into 90 dev questions and 44 held-out questions.

I tuned gemma4:12b as a judge. The judge and I separately reviewed the replies to the dev set; it agreed with my verdicts 91% of the time and was generally stricter than I was.

The final configuration scored 52% on pass@1 on the holdout set, up from 36% for the starting setup. Given the right notes directly, the answer model scores ~4 points higher, so most remaining misses come from the answer model, not from search.

## Token cost  

The token and time cost for one question is as follows:

| Kind of question | Model calls | Time (median) | Tokens in / out |
| ------------------------------------------------- | ---------------------- | ---------------------- | ----------------- |
| Plain question (no date or cue word) | label + answer | 4.8 s | ~1,460 / ~34 |
| Has a cue word (when, last, first, how many, did) | + router call | ~6 s (est.) | + ~400 / ~15 |
| Follow-up in a conversation | + rewrite call | ~6–7 s (est.) | + 200–1,400 / ~25 |
| Model answers NOT FOUND | answer step runs again | ~9–10 s (est.) | about ×2 |
  
There is no API cost, and each question costs less than $0.0001 in electricity.

Only the plain questions were measured; the other three rows in the table were estimated based on their prompt lengths. Generally, list and multi-note questions cost the most tokens, whereas fact or pick questions cost the least.
  
## Metrics

For other users, I'd track the size of their document database, their computing resources, the types of questions they're asking, and the accuracy of the answers (there is a feedback mechanism to grade each reply as good/partial/wrong). For databases with 100,000+ documents, I would consider HNSW search or Graph RAG. I'd also test whether questions should be re-categorized beyond the 5 I identified, which would change how documents are filtered and how prompts are written.

## Risks  

The biggest risk was the model returning incorrect answers; doing so would force me to search the text myself, which defeats the purpose of this tool. Given the privacy constraint, I was limited to models that fit in 16GB of RAM; these small models pale in comparison to 30B+ parameter models and cloud-hosted models.

As shown in evals, it answers over half of the questions correctly, and in daily use on my journal, it works well enough for what I need. It still misses some questions it should be able to answer, or gives short answers to questions that should have richer replies. There is a citation check to verify quotes against passages and prevent inventing details.
