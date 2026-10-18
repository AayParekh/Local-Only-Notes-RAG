import argparse
import re

import ollama

from journal_rag.config import load_config
from journal_rag.embed import load_index
from journal_rag.search import search

# Forces the model to use only the passages provided, and to cite them in square brackets with a short quote.
# Say 'NOT FOUND' rather than guess
# KB:SPEC (§5.6) prototype. Known failure modes: more passages can hurt (3 right, 5 hedged, 8 NOT FOUND on one fact question),
# wrong citation numbers, "NOT FOUND" appended to a long answer, partial answers to broad "what did I do" questions.
# KB:TODO (§5.6, step 10) generation fixes: k_final, passage order, URL cleanup, prompt, stricter NOT FOUND scoring.
SYSTEM = (
    "You answer questions about the user's personal notes. "
    "Use ONLY the numbered passages provided. Do not use outside knowledge.\n"
    "Rules:\n"
    "1. After each claim, cite the passage number in square brackets, like [2].\n"
    "2. With each citation, include a short exact quote from that passage "
    'in double quotes, under 12 words, like [2] "exact words from the passage".\n'
    "3. If the passages do not contain the answer, reply with exactly: NOT FOUND\n"
    "4. If passages conflict, say so and cite both. Never guess."
)

# The regex matches a citation like [2] "exact words from the passage". It captures the number and the quoted text. 
# The quoted text must be at least 8 characters long, to avoid matching empty quotes or very short phrases.
CITE = re.compile(r'\[(\d+)\]\s*"([^"]{8,})"')

# Turns curly quotes into straight ones. Applied to both the answer and the passages before comparing them.
_QUOTES = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'"})

# Lowercases and normalizes whitespace and quotes. Used to check that quoted phrases are actually in the cited passages.
def norm(s):
    return " ".join(s.translate(_QUOTES).lower().split())

# Labels the chunks with numbers, and builds a prompt for the LLM that includes the question and the numbered passages.
def build_prompt(question, passages):
    blocks = [f"[{n}] {text}" for n, text in enumerate(passages, 1)]
    return "PASSAGES\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"

# Flags an answer with problems, such as citing a passage that doesn't exist, or quoting text that isn't in the cited passage.
# Each citation must be followed by a short quote from the cited passage. If the answer says NOT FOUND, it is allowed to have no citations.
# KB:LIMIT (§5.6) a pass means "no obvious fabrication", not "the answer is right". "NOT FOUND" plus citations is not special-cased.
def check_citations(answer, passages):
    """Return a list of problems. An empty list means the checks passed."""
    a = answer.translate(_QUOTES)
    labels = [int(n) for n in re.findall(r"\[(\d+)\]", a)]
    if "NOT FOUND" in a.upper() and not labels:
        return []
    if not labels:
        return ["no citations"]
    problems = []
    valid = {n for n in labels if 1 <= n <= len(passages)}
    for n in sorted(set(labels) - valid):
        problems.append(f"cites [{n}] but only {len(passages)} passages exist")
    pairs = [(int(n), q) for n, q in CITE.findall(a)]
    for n in sorted(valid - {n for n, _ in pairs}):
        problems.append(f"[{n}] has no quote right after it")
    for n, q in pairs:
        if n in valid and norm(q) not in norm(passages[n - 1]):
            problems.append(f"quote after [{n}] is not in passage {n}")
    return problems

# Answer the question using the passages, and check that the citations are valid. Returns the answer text, the hits (index and score), the passages, and a list of problems with the citations.
def answer_question(question, cfg, model, chunks, vecs, kinds=None, think=False,
                    k=None, chunk_ids=None):
    # KB:GOTCHA chunk_ids bypasses retrieval (debugging aid, `--chunk-ids`); it ignores kinds and k.
    # If the keyword is in other chunks of the hit's note but not the one sent, search ranked the note right and generation got the wrong
    # piece. If the keyword is in the chunk sent and the model still says NOT FOUND, the problem is the prompt or model; try --think.
    if chunk_ids:
        pos ={cid: i for i, cid in enumerate(chunks["chunk_id"])}
        hits = [(pos[c], 0.0) for c in chunk_ids]
    else:
        hits = search(question, cfg, model, chunks, vecs,
                      top_k=k or cfg["k_final"], kinds=kinds, collapse=False)
    passages = [chunks.at[i, "text"] for i, _ in hits]
    r = ollama.chat(
        model=cfg["llm_model"],
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(question, passages)},
        ],
        # KB:GOTCHA think=False by default (§5.6): thinking mode ran >5 minutes and spun up the fans. Only enable for a specific experiment.
        options={"temperature": 0.1, "num_ctx": 8192}, # temperature = 0.1 means the model will be more deterministic and less random. num_ctx = 8192 means the model can use up to 8192 tokens of context, which is enough for the passages and the question.
        think=think,
    )
    text = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).strip() # remove the thinking text if present
    return text, hits, passages, check_citations(text, passages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--kinds", nargs="*", default=None)
    ap.add_argument("--chars", type=int, default=200)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--chunk-ids", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config()
    model, chunks, vecs = load_index(cfg)
    text, hits, passages, problems = answer_question(
        args.question, cfg, model, chunks, vecs, args.kinds, args.think, args.k, args.chunk_ids)

    print("\nANSWER\n" + text)
    print("\nCITATION CHECK: " + ("passed" if not problems else "FLAGGED"))
    for p in problems:
        print("  -", p)
    # KB:PRIVACY (§2) the answer and titles always print; use --chars 0 to hide passage text before pasting output anywhere.
    print(f"\nPASSAGES SENT: {len(passages)}")
    for n, ((i, score), text_) in enumerate(zip(hits, passages), 1):
        row = chunks.loc[i]
        print(f"[{n}] {score:.3f} | {row['kind']} | chunk #{row['chunk_id'].split('#')[-1]} | {row['title']}")
        print("    " + " ".join(text_.split())[:args.chars])


if __name__ == "__main__":
    main()