<!-- Re-render both charts (PNG, PDF) after editing their mermaid blocks; Attachments/7E5D776D-...png is a copy of
pipeline-pretty.png (DESIGN.md embeds it). Mermaid CLI 11: version 12 stacks ③ and ④ vertically and drops the curves.
Copy each ```mermaid block to <name>.mmd, then:
  npx -y @mermaid-js/mermaid-cli@11 -i pipeline.mmd -o docs/pipeline.png -s 3 -b white
  npx -y @mermaid-js/mermaid-cli@11 -i pipeline.mmd -o docs/pipeline.pdf --pdfFit -b white
  npx -y @mermaid-js/mermaid-cli@11 -i pipeline-pretty.mmd -o docs/pipeline-pretty.png -s 3 -b white --cssFile docs/pipeline-pretty.css
  npx -y @mermaid-js/mermaid-cli@11 -i pipeline-pretty.mmd -o docs/pipeline-pretty.pdf --pdfFit -b white --cssFile docs/pipeline-pretty.css
  cp docs/pipeline-pretty.png Attachments/7E5D776D-2A8C-4768-AFC1-A610F1A6A8B1.png
-->
# Pipeline at a glance (styled copy)

The same chart as [pipeline.md](pipeline.md), styled for a report. Coral steps call a local model through Ollama;
white steps are plain code; dark pills are where a question comes in or a reply goes out. Dashed arrows are
fallbacks. The exported `pipeline-pretty.png` and `.pdf` also use `pipeline-pretty.css` (lighter arrows and
labels), which GitHub's renderer ignores.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "'Avenir Next', 'Helvetica Neue', Arial, sans-serif", "fontSize": "15px", "primaryColor": "#ffffff", "primaryBorderColor": "#94a3b8", "primaryTextColor": "#0f172a", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "clusterBkg": "#f8fafc", "clusterBorder": "#e2e8f0", "titleColor": "#0f172a"}, "flowchart": {"curve": "basis", "nodeSpacing": 22, "rankSpacing": 34, "padding": 10, "subGraphTitleMargin": {"top": 8, "bottom": 14}}}}%%
flowchart TB
  classDef step fill:#ffffff,stroke:#94a3b8,stroke-width:1.2px,color:#0f172a
  classDef llm fill:#fff1ea,stroke:#ea580c,stroke-width:1.8px,color:#7c2d12
  classDef store fill:#e0ecff,stroke:#2563eb,stroke-width:1.6px,color:#1e3a8a
  classDef io fill:#1e293b,stroke:#1e293b,color:#ffffff
  classDef warn fill:#fffbeb,stroke:#d97706,stroke-width:1.2px,stroke-dasharray:4 3,color:#78350f
  classDef gate fill:#f1f5f9,stroke:#64748b,stroke-width:1.2px,color:#0f172a

  subgraph ING["<b>① Index Day One entries</b> · before every question"]
    DO(["Day One app"]):::io
    FETCH("Fetch all entries via<br/>Day One's MCP server<br/>read-only · ≤ every 30 s"):::step
    DIFF{"Entry text<br/>changed?"}:::gate
    CHUNK("Clean and chunk<br/>title = date + heading<br/>150 tokens, 50 overlap"):::step
    EMB("Embed chunks<br/>bge-small-en-v1.5"):::step
    IDX[("Index in ~/.cache<br/>chunks · vectors")]:::store
    STALE("Day One locked:<br/>keep saved index"):::warn
    DO --> FETCH --> DIFF
    DIFF -->|new or edited| CHUNK --> EMB --> IDX
    DIFF -->|deleted| IDX
    FETCH -.->|fails| STALE
  end

  subgraph ASK["<b>② Choose which entries to search</b>"]
    IN(["Question: web page,<br/>terminal or MCP client"]):::io
    RW("Rewrite a follow-up<br/>question to stand alone"):::llm
    DATE("Date rules (regex)<br/>'last week', 'in March'<br/>→ a span of days"):::step
    TGT("Name kind + target<br/>'last time I saw Sam'<br/>→ last + Sam"):::llm
    CNT(["count: dated list of<br/>entries titled with it"]):::io
    WD("when / did: entries<br/>holding the target's words<br/>or a name spelt like it"):::step
    LF("last / first: newest or<br/>oldest day holding them<br/>or a name spelt like it"):::step
    DAY("day / period:<br/>entries in the span"):::step
    ALL("otherwise:<br/>all entries"):::step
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

  subgraph RAG["<b>③ Retrieve and answer</b> · within those entries"]
    direction LR
    DENSE("Dense search<br/>+ rare-word bonus<br/>→ top 10 chunks"):::step
    QTYPE("Label the question<br/>fact · pick · list ·<br/>multi-note · opinion"):::llm
    GEN("Answer: gemma4:e4b<br/>passages dated if ②<br/>picked the entries<br/>cite [n] + quote<br/>or NOT FOUND"):::llm
    CHK("Citation check (code)<br/>quotes are in passages"):::step
    DENSE --> QTYPE --> GEN --> CHK
  end
  IDX -->|chunks + vectors| RAG
  WD --> RAG
  LF --> RAG
  DAY --> RAG
  ALL --> RAG

  subgraph OUT["<b>④ Serve</b>"]
    direction LR
    NF{"NOT<br/>FOUND?"}:::gate
    SL("Re-run ③ once on<br/>the 4 best entries"):::step
    SERVE(["Reply: answer, cited<br/>entries, steps, flags"]):::io
    NF -->|yes| SL --> SERVE
    NF -->|no| SERVE
  end
  RAG --> OUT

  style ING fill:#f4f7fb,stroke:#dbe3ee,stroke-width:1px
  style ASK fill:#f7f5fc,stroke:#e4def3,stroke-width:1px
  style RAG fill:#f2f8f5,stroke:#d6e9de,stroke-width:1px
  style OUT fill:#fbf7f2,stroke:#efe2d0,stroke-width:1px
```
