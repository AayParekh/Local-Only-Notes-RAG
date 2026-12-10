# Pipeline at a glance

One chart, from pulling Day One entries to serving an answer. It follows the code as of December 2026 (prompt
`v14`, `config.yaml`); `context.md` explains why each step is the way it is. Orange steps call a local model through
Ollama; every other step is plain code. Dashed arrows are fallbacks. Only a follow-up question is rewritten; the
kind and target named in ② only choose which entries are searched, and the question reaches ③ unchanged. When ②
picked the entries (anything but "all entries"), each passage the answer model reads is labelled with its date.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 18, "rankSpacing": 30, "padding": 6, "subGraphTitleMargin": {"top": 4, "bottom": 6}}}}%%
flowchart TB
  classDef llm fill:#ffd8c2,stroke:#c2410c,color:#1a1a1a,stroke-width:1.5px
  classDef store fill:#d6e6ff,stroke:#1d4ed8,color:#1a1a1a
  classDef io fill:#ffffff,stroke:#1a1a1a,color:#1a1a1a,stroke-width:2px
  classDef stop fill:#fff1b8,stroke:#a16207,color:#1a1a1a

  subgraph ING["① Index Day One entries, before every question"]
    DO[/"Day One app"/]:::io
    FETCH["Fetch all entries via<br/>Day One's MCP server<br/>read-only · ≤ every 30 s"]
    DIFF{"Entry text<br/>changed?"}
    CHUNK["Clean and chunk<br/>title = date + heading<br/>150 tokens, 50 overlap"]
    EMB["Embed chunks<br/>bge-small-en-v1.5"]
    IDX[("Index in ~/.cache<br/>chunks · vectors")]:::store
    STALE["Day One locked:<br/>keep saved index"]:::stop
    DO --> FETCH --> DIFF
    DIFF -->|new or edited| CHUNK --> EMB --> IDX
    DIFF -->|deleted| IDX
    FETCH -.->|fails| STALE
  end

  subgraph ASK["② Choose which entries to search"]
    IN[/"Question: web page,<br/>terminal or MCP client"/]:::io
    RW["Rewrite a follow-up<br/>question to stand alone"]:::llm
    DATE["Date rules (regex)<br/>'last week', 'in March'<br/>→ a span of days"]
    TGT["Name kind + target<br/>'last time I saw Sam'<br/>→ last + Sam"]:::llm
    CNT[/"count: dated list of<br/>entries titled with it"/]:::io
    WD["when / did: entries<br/>holding the target's words<br/>or a name spelt like it"]
    LF["last / first: newest or<br/>oldest day holding them<br/>or a name spelt like it"]
    DAY["day / period:<br/>entries in the span"]
    ALL["otherwise:<br/>all entries"]
    IN -->|follow-up| RW --> DATE
    IN -->|new| DATE
    DATE -->|"cue word: last, first,<br/>how many, when, did"| TGT
    TGT -->|count| CNT
    TGT -->|when / did| WD
    TGT -->|last / first| LF
    DATE -->|date only| DAY
    DATE -->|neither| ALL
    WD -.->|"no word match,<br/>date given"| DAY
    WD -.->|"no word match"| ALL
    LF -.->|"no word match"| ALL
  end

  subgraph RAG["③ Retrieve and answer within those entries"]
    direction LR
    DENSE["Dense search<br/>+ rare-word bonus<br/>→ top 10 chunks"]
    QTYPE["Label the question<br/>fact · pick · list ·<br/>multi-note · opinion"]:::llm
    GEN["Answer: gemma4:e4b<br/>passages dated if ②<br/>picked the entries<br/>cite [n] + quote<br/>or NOT FOUND"]:::llm
    CHK["Citation check (code)<br/>quotes are in passages"]
    DENSE --> QTYPE --> GEN --> CHK
  end
  IDX -->|chunks + vectors| RAG
  WD --> RAG
  LF --> RAG
  DAY --> RAG
  ALL --> RAG

  subgraph OUT["④ Serve"]
    direction LR
    NF{"NOT FOUND?"}
    SL["Re-run ③ once on<br/>the 4 best entries"]
    SERVE[/"Reply: answer, cited<br/>entries, steps, flags"/]:::io
    NF -->|yes| SL --> SERVE
    NF -->|no| SERVE
  end
  RAG --> OUT
```
