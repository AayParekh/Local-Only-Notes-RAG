import re
import unicodedata

# Words that carry no topic, so they are ignored when comparing question and note.
STOPWORDS = set("""a an the of to in on at for and or but if is are was were be been am do does
did have has had i me my mine we you your it its this that these those with from about as by
what which who whom whose where when why how much many can could would should will want
there here so not no any all some get got go going""".split())

QUOTE_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


# KB:SPEC the matching rule for note ids and for prep_questions' key-phrase presence check: NFKC, lowercase, curly -> straight
# quotes, then drop everything that is not a letter or digit (punctuation AND spaces). Answer scoring uses phrase_in instead.
# KB:GOTCHA spaces are gone, so "no" also matches inside "know" and a phrase can match across word boundaries;
# length checks therefore use the normalized length. \W is Unicode-aware, so accented/CJK phrases keep their letters.
def norm(text):
    text = _fold(text)
    return re.sub(r"[\W_]+", "", text)


def _fold(text):
    return unicodedata.normalize("NFKC", str(text)).casefold().translate(QUOTE_MAP)


# KB:SPEC the matching rule for key_phrases when scoring answers (evaluate.py). Whole-word for digits-only items and items of
# 2 characters or fewer (20, LA, No); everything else only has to start at a word start, so "Jan" matches "January".
# KB:DECISION digits-only items also reject a neighbouring decimal/thousands part ("20" is not in "20.5" or "1,200"), and
# ignore separators inside the item ("1,000" matches "1000"), as norm does. Separators between words match any run of punctuation/space.
def phrase_in(phrase, text):
    parts = re.findall(r"[^\W_]+", _fold(phrase))
    if not parts:
        return False
    joined = "".join(parts)
    start = r"(?<![^\W_])"
    end = r"(?![^\W_])"
    if joined.isdigit():
        pattern = (start + r"(?<![0-9][.,])" + r"[\W_]*".join(map(re.escape, parts))
                   + end + r"(?![.,][0-9])")
    else:
        pattern = start + r"[\W_]+".join(map(re.escape, parts)) + (end if len(joined) <= 2 else "")
    return re.search(pattern, _fold(text)) is not None


def stem(token):
    """Crude plural stripping so 'squats' matches 'squat'."""
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def content_words(text):
    """Set of lowercase topic words: letters/digits only, no stopwords, crudely stemmed."""
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    return {stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS}


def words_match(a, b):
    """Two topic words match if equal, or if one contains the other and both have 4+
    letters. The second rule catches run-together titles: 'anime' in 'animemanga'."""
    return a == b or (min(len(a), len(b)) >= 4 and (a in b or b in a))


def title_overlap(qw, tw):
    """How much a question and a note title share, from 0 to 1. Takes the larger of
    two views: the share of the question's topic words found in the title, and the
    share of the title's words found in the question. Short keyword questions
    ("Food source with the most protein" vs title "Protein") only show up in the
    second view; long titles only show up in the first."""
    if not qw or not tw:
        return 0.0
    q_hit = sum(any(words_match(w, t) for t in tw) for w in qw)
    t_hit = sum(any(words_match(w, t) for w in qw) for t in tw)
    return max(q_hit / len(qw), t_hit / len(tw))
