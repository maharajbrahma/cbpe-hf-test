from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.normalizers import NFC, Replace
from tokenizers.normalizers import Sequence as NormalizerSequence

SCRIPT_REGISTRY: Dict[str, Dict[str, object]] = {
    "devanagari": {  # Hindi, Marathi, Nepali, Sanskrit, Bodo, Dogri, Konkani, Maithili...
        "consonants": [chr(c) for c in range(0x0915, 0x093A)]
        + [chr(c) for c in (0x0958, 0x0959, 0x095A, 0x095B, 0x095C, 0x095D, 0x095E, 0x095F)],
        "matras": [chr(c) for c in range(0x093E, 0x094D)],
        "virama": "\u094D",
    },
    "bengali": {  # Bengali, Assamese, (Manipuri/Meitei is often digitized in Bengali script too)
        "consonants": [chr(c) for c in range(0x0995, 0x09BA)]
        + [chr(c) for c in (0x09DC, 0x09DD, 0x09DF)],
        "matras": [chr(c) for c in range(0x09BE, 0x09CD)],
        "virama": "\u09CD",
    },
    "gurmukhi": {  # Punjabi
        "consonants": [chr(c) for c in range(0x0A15, 0x0A3A)]
        + [chr(c) for c in (0x0A59, 0x0A5A, 0x0A5B, 0x0A5C, 0x0A5E)],
        "matras": [chr(c) for c in range(0x0A3E, 0x0A4D)],
        "virama": "\u0A4D",
    },
    "gujarati": {
        "consonants": [chr(c) for c in range(0x0A95, 0x0ABA)],
        "matras": [chr(c) for c in range(0x0ABE, 0x0ACD)],
        "virama": "\u0ACD",
    },
    "odia": {
        "consonants": [chr(c) for c in range(0x0B15, 0x0B3A)]
        + [chr(c) for c in (0x0B5C, 0x0B5D, 0x0B5F)],
        "matras": [chr(c) for c in range(0x0B3E, 0x0B4D)],
        "virama": "\u0B4D",
    },
    "tamil": {
        "consonants": [chr(c) for c in range(0x0B95, 0x0BBA)],
        "matras": [chr(c) for c in range(0x0BBE, 0x0BCD)],
        "virama": "\u0BCD",
    },
    "telugu": {
        "consonants": [chr(c) for c in range(0x0C15, 0x0C3A)],
        "matras": [chr(c) for c in range(0x0C3E, 0x0C4D)],
        "virama": "\u0C4D",
    },
    "kannada": {
        "consonants": [chr(c) for c in range(0x0C95, 0x0CBA)],
        "matras": [chr(c) for c in range(0x0CBE, 0x0CCD)],
        "virama": "\u0CCD",
    },
    "malayalam": {
        "consonants": [chr(c) for c in range(0x0D15, 0x0D3A)],
        "matras": [chr(c) for c in range(0x0D3E, 0x0D4D)],
        "virama": "\u0D4D",
    },
}

# Sangraha's per-language split codes -> script registry key (or None if the
# language's script doesn't fit the simple base+matra abugida model -- Latin,
# Perso-Arabic, or Ol Chiki -- in which case CBPE harmlessly degrades to
# plain BPE for that language). `mni` and `kas` are approximate: Manipuri is
# digitized in both Meitei Mayek and Bengali script depending on source, and
# Kashmiri appears in both Perso-Arabic and Devanagari; adjust if your data
# uses a different convention.
LANG_TO_SCRIPT: Dict[str, Optional[str]] = {
    "asm": "bengali", "ben": "bengali", "mni": "bengali",
    "brx": "devanagari", "doi": "devanagari", "gom": "devanagari",
    "hin": "devanagari", "mai": "devanagari", "mar": "devanagari",
    "nep": "devanagari", "san": "devanagari",
    "pan": "gurmukhi",
    "guj": "gujarati",
    "ori": "odia",
    "tam": "tamil",
    "tel": "telugu",
    "kan": "kannada",
    "mal": "malayalam",
    "eng": None,   # Latin
    "urd": None,   # Perso-Arabic
    "snd": None,   # Perso-Arabic
    "kas": None,   # mixed Perso-Arabic / Devanagari -- not modeled here
    "sat": None,   # Ol Chiki -- no dependent-vowel concept
}

PUA_START = 0xF0000  # Supplementary PUA-A; ~65k codepoints of headroom


# ==========================================================================
# 2. Building the protected-cluster <-> placeholder map
# ==========================================================================
#
# Two independent "obvious merge" patterns get wasted vocab/merge budget in
# plain BPE on Brahmic scripts:
#   (a) base + dependent vowel sign        e.g. क + ि  -> कि      (original CBPE)
#   (b) consonant + virama + consonant     e.g. च + ् छ -> च्छ    (conjuncts)
# We protect both, in two stages: conjuncts first (so a conjunct then acts
# like an ordinary consonant), then base-or-conjunct + matra on top.

def build_conjunct_units(consonants: Sequence[str], virama: str) -> List[str]:
    """All two-consonant conjuncts C1+virama+C2 (e.g. Devanagari "च्छ", "स्त").

    This is the full consonant x consonant cross-product -- convenient for a
    quick demo, but most of these pairs never occur in real text. For real
    corpora, prefer `discover_conjuncts_in_corpus` instead (see below), which
    only protects conjuncts that actually appear, and is far cheaper to run.
    """
    return [c1 + virama + c2 for c1 in consonants for c2 in consonants]


def discover_conjuncts_in_corpus(
    texts: Iterable[str],
    consonants: Sequence[str],
    virama: str,
    max_conjuncts: int = 2000,
) -> List[str]:
    """Scan a text sample for two-consonant conjuncts that actually occur.

    Real corpora typically contain a few hundred distinct conjuncts, not the
    thousands implied by the full cross-product -- so this is both cheaper
    (far fewer Replace rules to install) and more realistic (no rules for
    combinations that never show up).
    """
    consonant_set = set(consonants)
    found: set = set()
    for text in texts:
        i = 0
        n = len(text)
        while i < n - 2:
            if text[i] in consonant_set and text[i + 1] == virama and text[i + 2] in consonant_set:
                found.add(text[i:i + 3])
                i += 2  # allow overlapping chains, e.g. C1-vir-C2-vir-C3
            else:
                i += 1
        if len(found) >= max_conjuncts:
            break
    return sorted(found)


def build_full_cluster_map(
    base_chars: Sequence[str],
    dependent_chars: Sequence[str],
    conjuncts: Sequence[str] = (),
    pua_start: int = PUA_START,
) -> Dict[str, str]:
    """Two-stage cluster map: conjuncts first, then (base or conjunct) + matra.

    Stage 1: glue each given conjunct string (e.g. "च्छ") to its own atomic
    placeholder -- it now behaves like an ordinary consonant.
    Stage 2: glue (consonant OR a stage-1 placeholder) + dependent vowel sign
    into a final atomic placeholder -- the original CBPE step.
    """
    mapping: Dict[str, str] = {}
    codepoint = pua_start

    extended_base = list(base_chars)
    for conjunct in conjuncts:
        if conjunct in mapping:
            continue
        placeholder = chr(codepoint)
        mapping[conjunct] = placeholder
        codepoint += 1
        extended_base.append(placeholder)

    for base in extended_base:
        for dep in dependent_chars:
            cluster = base + dep
            if cluster in mapping:
                continue
            mapping[cluster] = chr(codepoint)
            codepoint += 1

    if codepoint > 0xFFFFD:
        raise ValueError("Too many clusters for the supplementary PUA-A plane; "
                          "use `discover_conjuncts_in_corpus` to shrink the conjunct set.")
    return mapping


def build_cluster_map(
    base_chars: Sequence[str],
    dependent_chars: Sequence[str],
    pua_start: int = PUA_START,
) -> Dict[str, str]:
    """Map every (base + dependent) two-codepoint cluster to a unique PUA codepoint.

    Kept as a simple, conjunct-free building block / for backwards compatibility;
    `build_full_cluster_map` is the one `ConstrainedBPETokenizer` actually uses.
    """
    return build_full_cluster_map(base_chars, dependent_chars, conjuncts=(), pua_start=pua_start)


# ==========================================================================
# 3. The CBPE tokenizer wrapper
# ==========================================================================

class ConstrainedBPETokenizer:
    """A CBPE tokenizer: standard HF BPE, with protected base+matra (and
    optionally consonant-conjunct) clusters."""

    def __init__(
        self,
        base_chars: Sequence[str] = (),
        dependent_chars: Sequence[str] = (),
        conjuncts: Sequence[str] = (),
        unk_token: str = "<unk>",
        cluster_to_pua: Optional[Dict[str, str]] = None,
    ):
        # Normally built from one script's chars; `for_languages()` instead
        # passes a pre-merged `cluster_to_pua` spanning several scripts at
        # once (each script's clusters built independently, to avoid the
        # nonsensical/wasteful cross-product of e.g. a Devanagari consonant
        # with a Tamil vowel sign -- see `for_languages` below).
        if cluster_to_pua is not None:
            self.cluster_to_pua: Dict[str, str] = dict(cluster_to_pua)
        else:
            self.cluster_to_pua = build_full_cluster_map(base_chars, dependent_chars, conjuncts=conjuncts)
        self.pua_to_cluster: Dict[str, str] = {v: k for k, v in self.cluster_to_pua.items()}
        self.unk_token = unk_token

        self.tokenizer = Tokenizer(models.BPE(unk_token=unk_token))
        # NFC first: web-scraped Indic text (Sangraha included) mixes composed
        # and decomposed Unicode forms of the same character. Without
        # normalizing, two byte-for-byte-different spellings of the same
        # syllable fragment the vocab into near-duplicate entries -- and our
        # literal-string Replace rules below would silently miss the
        # decomposed variant entirely. Then glue protected clusters into
        # atomic placeholders BEFORE pre-tokenization / BPE ever runs. An
        # empty cluster list (non-abugida languages) just means "nothing
        # protected" -- behaves as plain BPE (still NFC-normalized).
        self.tokenizer.normalizer = NormalizerSequence(
            [NFC()] + [Replace(cluster, placeholder) for cluster, placeholder in self.cluster_to_pua.items()]
        )
        # Metaspace keeps word boundaries recoverable at decode time.
        self.tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        self.tokenizer.decoder = decoders.Metaspace()

    @classmethod
    def for_language(
        cls,
        lang_code: str,
        unk_token: str = "<unk>",
        protect_conjuncts: bool = True,
        conjunct_discovery_corpus: Optional[Iterable[str]] = None,
    ) -> "ConstrainedBPETokenizer":
        """Build a CBPE tokenizer pre-configured for a Sangraha language code.

        If `conjunct_discovery_corpus` is given (recommended -- e.g. pass your
        training texts), conjunct protection is built from conjuncts that
        actually occur in that sample. Otherwise it falls back to the full
        consonant x consonant cross-product, which is slower to build and
        protects many combinations that never occur in real text.
        """
        script = LANG_TO_SCRIPT.get(lang_code)
        if script is None:
            return cls([], [], unk_token=unk_token)
        spec = SCRIPT_REGISTRY[script]
        conjuncts: List[str] = []
        virama = spec.get("virama")
        if protect_conjuncts and virama:
            if conjunct_discovery_corpus is not None:
                conjuncts = discover_conjuncts_in_corpus(conjunct_discovery_corpus, spec["consonants"], virama)
            else:
                conjuncts = build_conjunct_units(spec["consonants"], virama)
        return cls(spec["consonants"], spec["matras"], conjuncts=conjuncts, unk_token=unk_token)

    @classmethod
    def for_languages(
        cls,
        lang_codes: Sequence[str],
        unk_token: str = "<unk>",
        protect_conjuncts: bool = True,
        conjunct_discovery_corpus_by_lang: Optional[Dict[str, Sequence[str]]] = None,
    ) -> "ConstrainedBPETokenizer":
        """Build one CBPE tokenizer that protects clusters for every distinct
        script among `lang_codes` -- for training a single shared/multilingual
        tokenizer.

        Each script's clusters are built independently (consonants only ever
        combine with matras/conjuncts from their *own* script) and then merged
        into non-overlapping placeholder ranges -- this avoids the nonsensical
        and wasteful cross-product you'd get from blindly unioning every
        script's consonants with every script's vowel signs.
        """
        scripts_in_order: List[str] = []
        for lang_code in lang_codes:
            script = LANG_TO_SCRIPT.get(lang_code)
            if script and script not in scripts_in_order:
                scripts_in_order.append(script)

        merged_map: Dict[str, str] = {}
        next_pua = PUA_START
        for script in scripts_in_order:
            spec = SCRIPT_REGISTRY[script]
            virama = spec.get("virama")
            conjuncts: List[str] = []
            if protect_conjuncts and virama:
                if conjunct_discovery_corpus_by_lang is not None:
                    corpus = [
                        text
                        for lc in lang_codes
                        if LANG_TO_SCRIPT.get(lc) == script
                        for text in conjunct_discovery_corpus_by_lang.get(lc, [])
                    ]
                    conjuncts = discover_conjuncts_in_corpus(corpus, spec["consonants"], virama) if corpus else []
                # else: skip conjunct protection for this script. The full
                # consonant x consonant cross-product fallback used by
                # `for_language` is fine for one script, but stacking it
                # across several scripts here can overflow the PUA-A budget
                # -- so in multilingual mode we only ever protect conjuncts
                # that a discovery corpus actually confirms occur. Pass
                # `conjunct_discovery_corpus_by_lang` (e.g. your training
                # texts) to get conjunct protection here.
            script_map = build_full_cluster_map(spec["consonants"], spec["matras"], conjuncts=conjuncts, pua_start=next_pua)
            merged_map.update(script_map)
            if script_map:
                next_pua = max(ord(v) for v in script_map.values()) + 1

        return cls(cluster_to_pua=merged_map, unk_token=unk_token)

    # -- training -----------------------------------------------------------

    def train_from_iterator(
        self,
        iterator: Iterable[str],
        vocab_size: int = 4000,
        min_frequency: int = 2,
        special_tokens: Optional[List[str]] = None,
    ) -> None:
        special_tokens = special_tokens or ["<unk>", "<pad>", "<s>", "</s>"]
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=False,
        )
        self.tokenizer.train_from_iterator(iterator, trainer=trainer)

    # -- human-readable helpers ----------------------------------------------

    def _reverse_substitute(self, text: str) -> str:
        # Fixed-point loop: a matra-stage placeholder can expand into text that
        # still contains a conjunct-stage placeholder, which needs its own pass.
        changed = True
        while changed:
            changed = False
            for placeholder, cluster in self.pua_to_cluster.items():
                if placeholder in text:
                    text = text.replace(placeholder, cluster)
                    changed = True
        return text

    def get_human_readable_vocab(self) -> Dict[str, int]:
        return {self._reverse_substitute(tok): idx for tok, idx in self.tokenizer.get_vocab().items()}

    # -- encode / decode ------------------------------------------------------

    def encode(self, text: str) -> Tuple[List[int], List[str]]:
        enc = self.tokenizer.encode(text)
        readable_tokens = [self._reverse_substitute(t) for t in enc.tokens]
        return enc.ids, readable_tokens

    def decode(self, ids: List[int]) -> str:
        raw = self.tokenizer.decode(ids)
        return self._reverse_substitute(raw)

    # -- persistence ----------------------------------------------------------

    def save(self, path: str) -> None:
        self.tokenizer.save(path)

    @classmethod
    def load(cls, path: str, base_chars: Sequence[str], dependent_chars: Sequence[str]) -> "ConstrainedBPETokenizer":
        obj = cls(base_chars, dependent_chars)
        obj.tokenizer = Tokenizer.from_file(path)
        return obj


# ==========================================================================
# 4. Verification: confirm the constraint actually holds
# ==========================================================================

def find_orphan_tokens(vocab_tokens: Iterable[str], bad_leading_chars: Sequence[str]) -> List[str]:
    """Return any vocab token that starts with one of `bad_leading_chars`.

    Used for dependent vowel signs (matras) and virama -- under CBPE neither
    should ever lead a token, since both only make sense attached to a
    preceding base character.
    """
    bad_set = set(bad_leading_chars)
    return [tok for tok in vocab_tokens if len(tok) > 1 and tok[0] in bad_set]


def find_orphan_matra_tokens(vocab_tokens: Iterable[str], matra_chars: Sequence[str]) -> List[str]:
    """Backwards-compatible alias: orphan check restricted to matras only."""
    return find_orphan_tokens(vocab_tokens, matra_chars)


# ==========================================================================
# 5. Loading text from AI4Bharat's Sangraha corpus
# ==========================================================================
#
# Sangraha (arXiv:2403.06350, `ai4bharat/sangraha` on the HF Hub) is ~705GB
# of cleaned pretraining text across 22 Indic languages + English, in three
# subsets:
#   - "verified":   columns doc_id, type, text  (highest quality)
#   - "unverified": columns doc_id, text         (larger, less vetted)
#   - "synthetic":  columns doc_id, text         (translated / transliterated)
# Each subset has one split per language, named with Sangraha's 3-letter
# codes (hin, ben, tam, tel, ... -- see LANG_TO_SCRIPT above for the full list).
#
# NOTE: streaming Sangraha requires outbound network access to
# huggingface.co (`pip install datasets`). If you're running somewhere
# without that access, use `load_local_texts()` against a local copy
# instead -- e.g. after `huggingface-cli download ai4bharat/sangraha
# --include "verified/hin/*" --local-dir ./sangraha_local`.

SANGRAHA_REPO = "ai4bharat/sangraha"


def load_sangraha_texts(
    lang_code: str,
    subset: str = "verified",
    max_docs: int = 5000,
) -> List[str]:
    """Stream up to `max_docs` raw documents for one Sangraha language/subset."""
    from datasets import load_dataset

    ds = load_dataset(
        SANGRAHA_REPO,
        data_dir=f"{subset}/{lang_code}",
        split='train',
        streaming=True,
    )
    texts: List[str] = []
    for row in ds:
        texts.append(row["text"])
        if len(texts) >= max_docs:
            break
    return texts


def load_local_texts(
    path: str,
    text_field: str = "text",
    max_docs: Optional[int] = None,
) -> List[str]:
    """Load documents from a local cache of Sangraha-style files.

    Accepts a directory of `.parquet` shards (Sangraha's native format, each
    with a `text` column -- this is what `load_local_texts(<lang_dir>)`
    expects), a single `.parquet` file, a `.jsonl`/`.json` file (one record
    per line), or a plain `.txt` file (one document per non-empty line).
    """
    texts: List[str] = []

    def done() -> bool:
        return max_docs is not None and len(texts) >= max_docs

    files = sorted(glob.glob(os.path.join(path, "*.parquet"))) if os.path.isdir(path) else [path]

    for fp in files:
        if done():
            break
        if fp.endswith(".parquet"):
            import pandas as pd
            df = pd.read_parquet(fp, columns=[text_field])
            for value in df[text_field]:
                texts.append(value)
                if done():
                    break
        elif fp.endswith(".jsonl") or fp.endswith(".json"):
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    texts.append(json.loads(line)[text_field])
                    if done():
                        break
        else:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        texts.append(line)
                    if done():
                        break
    return texts


# ==========================================================================
# 6. Fertility evaluation: tokens-per-word, CBPE vs. plain BPE
# ==========================================================================
#
# "Fertility" is the standard subword-tokenizer metric: the average number
# of subword tokens a tokenizer produces per whitespace-delimited word.
# Lower fertility means fewer pieces are needed to represent the same text.
# We measure it on held-out text (not used for training).

def build_plain_bpe(unk_token: str = "<unk>") -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=unk_token))
    # Same NFC normalization as ConstrainedBPETokenizer, so any fertility
    # difference we measure is attributable to cluster protection alone, not
    # to one tokenizer getting NFC and the other not.
    tok.normalizer = NormalizerSequence([NFC()])
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    return tok


def train_plain_bpe(
    texts: Iterable[str],
    vocab_size: int,
    min_frequency: int = 2,
    special_tokens: Optional[List[str]] = None,
) -> Tokenizer:
    special_tokens = special_tokens or ["<unk>", "<pad>", "<s>", "</s>"]
    tok = build_plain_bpe()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency,
        special_tokens=special_tokens, show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def fertility(tokenize_fn, texts: Iterable[str]) -> Dict[str, float]:
    """tokens-per-word fertility AND bytes-per-token of `tokenize_fn` over `texts`.

    `tokenize_fn(text) -> List[str]` should return the tokenizer's pieces.
    Fertility's denominator (whitespace words) is a shaky unit for scripts/
    styles with inconsistent word boundaries; bytes-per-token sidesteps that
    and is what actually drives sequence length / context-window usage.
    """
    total_words = 0
    total_tokens = 0
    total_bytes = 0
    for text in texts:
        if not text:
            continue
        total_words += len(text.split())
        total_tokens += len(tokenize_fn(text))
        total_bytes += len(text.encode("utf-8"))
    return {
        "words": total_words,
        "tokens": total_tokens,
        "bytes": total_bytes,
        "fertility": (total_tokens / total_words) if total_words else float("nan"),
        "bytes_per_token": (total_bytes / total_tokens) if total_tokens else float("nan"),
    }


def build_fixed_sample(texts: Sequence[str], max_chars: int = 1000) -> str:
    """Concatenate texts up to a character budget.

    Used for the "sequence length on a fixed text sample" metric: a stable,
    same-size chunk of text gets fed through each tokenizer so the resulting
    token *counts* (not a ratio) are directly comparable -- useful for
    concretely reasoning about context-window usage / compute cost.
    """
    parts: List[str] = []
    total = 0
    for text in texts:
        if not text or total >= max_chars:
            continue
        parts.append(text)
        total += len(text)
    sample = " ".join(parts)
    return sample[:max_chars]


@dataclass
class LanguageEvalResult:
    lang_code: str
    script: Optional[str]
    n_train_docs: int
    n_eval_docs: int
    cbpe_vocab_size: int
    plain_vocab_size: int
    cbpe_fertility: float
    plain_fertility: float
    cbpe_bytes_per_token: float
    plain_bytes_per_token: float
    cbpe_orphan_matra_tokens: int
    plain_orphan_matra_tokens: int
    # Fixed-size text chunk (same chars across CBPE/plain) -> absolute token
    # counts, not a ratio -- concretely "this much text becomes this many tokens".
    fixed_sample_chars: int
    fixed_sample_bytes: int
    fixed_sample_cbpe_tokens: int
    fixed_sample_plain_tokens: int
    # (original_text, cbpe_tokens, plain_bpe_tokens) for a handful of held-out
    # examples -- for human inspection of what each tokenizer actually does.
    segmentation_samples: List[Tuple[str, List[str], List[str]]] = field(default_factory=list)


def evaluate_language(
    lang_code: str,
    texts: Sequence[str],
    vocab_size: int = 8000,
    min_frequency: int = 2,
    eval_fraction: float = 0.1,
    protect_conjuncts: bool = True,
    n_segmentation_samples: int = 10,
    fixed_sample_chars: int = 1000,
) -> LanguageEvalResult:
    """Train CBPE + plain BPE on `texts` for one language and compare fertility."""
    if len(texts) < 10:
        raise ValueError(f"Need at least 10 documents for {lang_code}, got {len(texts)}")

    n_eval = max(1, int(len(texts) * eval_fraction))
    train_texts, eval_texts = list(texts[:-n_eval]), list(texts[-n_eval:])

    script = LANG_TO_SCRIPT.get(lang_code)
    matra_chars = SCRIPT_REGISTRY[script]["matras"] if script else []
    virama = SCRIPT_REGISTRY[script].get("virama") if script else None
    bad_leading_chars = list(matra_chars) + ([virama] if virama else [])

    # Discover conjuncts straight from the training split -- cheaper and more
    # realistic than the full consonant x consonant cross-product.
    cbpe = ConstrainedBPETokenizer.for_language(
        lang_code, protect_conjuncts=protect_conjuncts, conjunct_discovery_corpus=train_texts
    )
    cbpe.train_from_iterator(train_texts, vocab_size=vocab_size, min_frequency=min_frequency)

    plain = train_plain_bpe(train_texts, vocab_size=vocab_size, min_frequency=min_frequency)

    cbpe_vocab_tokens = list(cbpe.get_human_readable_vocab().keys())
    plain_vocab_tokens = list(plain.get_vocab().keys())

    cbpe_fert = fertility(lambda t: cbpe.encode(t)[1], eval_texts)
    plain_fert = fertility(lambda t: plain.encode(t).tokens, eval_texts)

    fixed_sample = build_fixed_sample(eval_texts, max_chars=fixed_sample_chars)
    fixed_sample_cbpe_tokens = len(cbpe.encode(fixed_sample)[1]) if fixed_sample else 0
    fixed_sample_plain_tokens = len(plain.encode(fixed_sample).tokens) if fixed_sample else 0

    segmentation_samples: List[Tuple[str, List[str], List[str]]] = []
    for text in eval_texts[:n_segmentation_samples]:
        _, cbpe_tokens = cbpe.encode(text)
        plain_tokens = plain.encode(text).tokens
        segmentation_samples.append((text, cbpe_tokens, plain_tokens))

    return LanguageEvalResult(
        lang_code=lang_code,
        script=script,
        n_train_docs=len(train_texts),
        n_eval_docs=len(eval_texts),
        cbpe_vocab_size=len(cbpe_vocab_tokens),
        plain_vocab_size=len(plain_vocab_tokens),
        cbpe_fertility=cbpe_fert["fertility"],
        plain_fertility=plain_fert["fertility"],
        cbpe_bytes_per_token=cbpe_fert["bytes_per_token"],
        plain_bytes_per_token=plain_fert["bytes_per_token"],
        cbpe_orphan_matra_tokens=len(find_orphan_tokens(cbpe_vocab_tokens, bad_leading_chars)) if bad_leading_chars else 0,
        plain_orphan_matra_tokens=len(find_orphan_tokens(plain_vocab_tokens, bad_leading_chars)) if bad_leading_chars else 0,
        fixed_sample_chars=len(fixed_sample),
        fixed_sample_bytes=len(fixed_sample.encode("utf-8")),
        fixed_sample_cbpe_tokens=fixed_sample_cbpe_tokens,
        fixed_sample_plain_tokens=fixed_sample_plain_tokens,
        segmentation_samples=segmentation_samples,
    )


def write_segmentation_samples(path: str, rows: Dict[str, Dict[int, LanguageEvalResult]]) -> None:
    """Write original text next to its CBPE and plain-BPE segmentation, for manual inspection."""
    with open(path, "w", encoding="utf-8") as f:
        for lang_code, per_size in rows.items():
            for vsize, r in per_size.items():
                f.write("=" * 80 + "\n")
                f.write(f"Language: {lang_code}  (script: {r.script or '-'})  vocab_size={vsize}\n")
                f.write("=" * 80 + "\n\n")
                if not r.segmentation_samples:
                    f.write("(no samples)\n\n")
                    continue
                for i, (original, cbpe_tokens, plain_tokens) in enumerate(r.segmentation_samples, 1):
                    f.write(f"[{i}]\n")
                    f.write(f"ORIGINAL : {original}\n")
                    f.write(f"CBPE     : {' | '.join(cbpe_tokens)}\n")
                    f.write(f"PLAIN BPE: {' | '.join(plain_tokens)}\n\n")


def print_comparison_table(results: List[LanguageEvalResult]) -> None:
    header = (f"{'lang':<6}{'script':<12}{'vocab(C/P)':<14}{'fertility(C/P)':<18}"
              f"{'bytes/tok(C/P)':<18}{'orphan(C/P)':<14}{'fixed-sample tok(C/P)':<24}")
    print(header)
    print("-" * len(header))
    for r in results:
        vocab = f"{r.cbpe_vocab_size}/{r.plain_vocab_size}"
        fert = f"{r.cbpe_fertility:.3f}/{r.plain_fertility:.3f}"
        bpt = f"{r.cbpe_bytes_per_token:.2f}/{r.plain_bytes_per_token:.2f}"
        orphan = f"{r.cbpe_orphan_matra_tokens}/{r.plain_orphan_matra_tokens}"
        fixed = f"{r.fixed_sample_cbpe_tokens}/{r.fixed_sample_plain_tokens} (of {r.fixed_sample_chars} chars)"
        script = r.script or "-"
        print(f"{r.lang_code:<6}{script:<12}{vocab:<14}{fert:<18}{bpt:<18}{orphan:<14}{fixed:<24}")


# ==========================================================================
# 6b. Multilingual evaluation: one shared tokenizer trained on pooled text
# ==========================================================================
#
# Per-language tokenizers (above) each get their own vocab budget, so they
# can't tell you what happens when many languages compete for one shared
# vocabulary -- which is the realistic scenario for an actual multilingual
# LLM tokenizer. This trains a single CBPE tokenizer (cluster-protected
# across every script present) and a single plain BPE tokenizer on the
# pooled training text from all requested languages, then reports fertility
# back out *per language* against that one shared vocab.

@dataclass
class MultilingualEvalResult:
    lang_codes: List[str]
    vocab_size: int
    cbpe_vocab_size: int
    plain_vocab_size: int
    per_lang_cbpe_fertility: Dict[str, float]
    per_lang_plain_fertility: Dict[str, float]
    per_lang_cbpe_bytes_per_token: Dict[str, float]
    per_lang_plain_bytes_per_token: Dict[str, float]
    per_lang_cbpe_orphan_tokens: Dict[str, int]
    per_lang_plain_orphan_tokens: Dict[str, int]
    overall_cbpe_fertility: float
    overall_plain_fertility: float
    overall_cbpe_bytes_per_token: float
    overall_plain_bytes_per_token: float
    # max/min fertility (and bytes-per-token) across languages, under the ONE
    # shared vocab -- 1.0 = perfectly even treatment, higher = some language
    # is paying substantially more tokens per word/byte than another.
    cbpe_fertility_fairness_ratio: float
    plain_fertility_fairness_ratio: float
    cbpe_bpt_fairness_ratio: float
    plain_bpt_fairness_ratio: float
    # Per-language fixed-size text chunk -> absolute token counts.
    fixed_sample_chars: Dict[str, int] = field(default_factory=dict)
    fixed_sample_cbpe_tokens: Dict[str, int] = field(default_factory=dict)
    fixed_sample_plain_tokens: Dict[str, int] = field(default_factory=dict)
    segmentation_samples: Dict[str, List[Tuple[str, List[str], List[str]]]] = field(default_factory=dict)


def fairness_ratio(per_lang_values: Dict[str, float]) -> float:
    """max/min ratio across languages: 1.0 = perfectly even, higher = less fair
    (some language pays substantially more tokens than another for the same
    amount of text, under a shared vocab)."""
    values = [v for v in per_lang_values.values() if v == v and v > 0]  # drop NaN/zero
    if len(values) < 2:
        return float("nan")
    return max(values) / min(values)


def evaluate_multilingual(
    lang_codes: Sequence[str],
    texts_by_lang: Dict[str, Sequence[str]],
    vocab_size: int = 16000,
    min_frequency: int = 2,
    eval_fraction: float = 0.1,
    protect_conjuncts: bool = True,
    n_segmentation_samples: int = 10,
    fixed_sample_chars: int = 1000,
) -> MultilingualEvalResult:
    """Train one shared CBPE + one shared plain BPE tokenizer on text pooled
    across `lang_codes`, then report fertility back out per language."""
    train_by_lang: Dict[str, List[str]] = {}
    eval_by_lang: Dict[str, List[str]] = {}
    for lang_code in lang_codes:
        texts = list(texts_by_lang[lang_code])
        if len(texts) < 10:
            raise ValueError(f"Need at least 10 documents for {lang_code}, got {len(texts)}")
        n_eval = max(1, int(len(texts) * eval_fraction))
        train_by_lang[lang_code] = texts[:-n_eval]
        eval_by_lang[lang_code] = texts[-n_eval:]

    pooled_train = [text for lang_code in lang_codes for text in train_by_lang[lang_code]]

    cbpe = ConstrainedBPETokenizer.for_languages(
        lang_codes, protect_conjuncts=protect_conjuncts, conjunct_discovery_corpus_by_lang=train_by_lang,
    )
    cbpe.train_from_iterator(pooled_train, vocab_size=vocab_size, min_frequency=min_frequency)

    plain = train_plain_bpe(pooled_train, vocab_size=vocab_size, min_frequency=min_frequency)

    cbpe_vocab_tokens = list(cbpe.get_human_readable_vocab().keys())
    plain_vocab_tokens = list(plain.get_vocab().keys())

    per_lang_cbpe_fert: Dict[str, float] = {}
    per_lang_plain_fert: Dict[str, float] = {}
    per_lang_cbpe_bpt: Dict[str, float] = {}
    per_lang_plain_bpt: Dict[str, float] = {}
    per_lang_cbpe_orphan: Dict[str, int] = {}
    per_lang_plain_orphan: Dict[str, int] = {}
    fixed_chars: Dict[str, int] = {}
    fixed_cbpe_toks: Dict[str, int] = {}
    fixed_plain_toks: Dict[str, int] = {}
    segmentation_samples: Dict[str, List[Tuple[str, List[str], List[str]]]] = {}

    pooled_words = pooled_bytes = pooled_cbpe_tokens = pooled_plain_tokens = 0

    for lang_code in lang_codes:
        eval_texts = eval_by_lang[lang_code]
        script = LANG_TO_SCRIPT.get(lang_code)
        matra_chars = SCRIPT_REGISTRY[script]["matras"] if script else []
        virama = SCRIPT_REGISTRY[script].get("virama") if script else None
        bad_leading_chars = list(matra_chars) + ([virama] if virama else [])

        cbpe_fert = fertility(lambda t: cbpe.encode(t)[1], eval_texts)
        plain_fert = fertility(lambda t: plain.encode(t).tokens, eval_texts)
        per_lang_cbpe_fert[lang_code] = cbpe_fert["fertility"]
        per_lang_plain_fert[lang_code] = plain_fert["fertility"]
        per_lang_cbpe_bpt[lang_code] = cbpe_fert["bytes_per_token"]
        per_lang_plain_bpt[lang_code] = plain_fert["bytes_per_token"]
        pooled_words += cbpe_fert["words"]
        pooled_bytes += cbpe_fert["bytes"]
        pooled_cbpe_tokens += cbpe_fert["tokens"]
        pooled_plain_tokens += plain_fert["tokens"]

        # Checked against the full shared vocab -- same script, same check as
        # the per-language case, just against the bigger pooled vocabulary.
        per_lang_cbpe_orphan[lang_code] = (
            len(find_orphan_tokens(cbpe_vocab_tokens, bad_leading_chars)) if bad_leading_chars else 0
        )
        per_lang_plain_orphan[lang_code] = (
            len(find_orphan_tokens(plain_vocab_tokens, bad_leading_chars)) if bad_leading_chars else 0
        )

        fixed_sample = build_fixed_sample(eval_texts, max_chars=fixed_sample_chars)
        fixed_chars[lang_code] = len(fixed_sample)
        fixed_cbpe_toks[lang_code] = len(cbpe.encode(fixed_sample)[1]) if fixed_sample else 0
        fixed_plain_toks[lang_code] = len(plain.encode(fixed_sample).tokens) if fixed_sample else 0

        samples = []
        for text in eval_texts[:n_segmentation_samples]:
            _, cbpe_tokens = cbpe.encode(text)
            plain_tokens = plain.encode(text).tokens
            samples.append((text, cbpe_tokens, plain_tokens))
        segmentation_samples[lang_code] = samples

    return MultilingualEvalResult(
        lang_codes=list(lang_codes),
        vocab_size=vocab_size,
        cbpe_vocab_size=len(cbpe_vocab_tokens),
        plain_vocab_size=len(plain_vocab_tokens),
        per_lang_cbpe_fertility=per_lang_cbpe_fert,
        per_lang_plain_fertility=per_lang_plain_fert,
        per_lang_cbpe_bytes_per_token=per_lang_cbpe_bpt,
        per_lang_plain_bytes_per_token=per_lang_plain_bpt,
        per_lang_cbpe_orphan_tokens=per_lang_cbpe_orphan,
        per_lang_plain_orphan_tokens=per_lang_plain_orphan,
        overall_cbpe_fertility=(pooled_cbpe_tokens / pooled_words) if pooled_words else float("nan"),
        overall_plain_fertility=(pooled_plain_tokens / pooled_words) if pooled_words else float("nan"),
        overall_cbpe_bytes_per_token=(pooled_bytes / pooled_cbpe_tokens) if pooled_cbpe_tokens else float("nan"),
        overall_plain_bytes_per_token=(pooled_bytes / pooled_plain_tokens) if pooled_plain_tokens else float("nan"),
        cbpe_fertility_fairness_ratio=fairness_ratio(per_lang_cbpe_fert),
        plain_fertility_fairness_ratio=fairness_ratio(per_lang_plain_fert),
        cbpe_bpt_fairness_ratio=fairness_ratio(per_lang_cbpe_bpt),
        plain_bpt_fairness_ratio=fairness_ratio(per_lang_plain_bpt),
        fixed_sample_chars=fixed_chars,
        fixed_sample_cbpe_tokens=fixed_cbpe_toks,
        fixed_sample_plain_tokens=fixed_plain_toks,
        segmentation_samples=segmentation_samples,
    )


def print_multilingual_table(result: MultilingualEvalResult) -> None:
    print(f"Shared vocab (target {result.vocab_size}): CBPE={result.cbpe_vocab_size}  Plain BPE={result.plain_vocab_size}")
    print(f"Overall pooled fertility    -- CBPE: {result.overall_cbpe_fertility:.3f}  "
          f"Plain BPE: {result.overall_plain_fertility:.3f}")
    print(f"Overall pooled bytes/token  -- CBPE: {result.overall_cbpe_bytes_per_token:.2f}  "
          f"Plain BPE: {result.overall_plain_bytes_per_token:.2f}")
    print(f"Fairness ratio (max/min across langs, 1.0=even) -- "
          f"fertility CBPE: {result.cbpe_fertility_fairness_ratio:.2f}  Plain: {result.plain_fertility_fairness_ratio:.2f}  "
          f"|  bytes/token CBPE: {result.cbpe_bpt_fairness_ratio:.2f}  Plain: {result.plain_bpt_fairness_ratio:.2f}")
    print()
    header = (f"{'lang':<6}{'fertility(C/P)':<18}{'bytes/tok(C/P)':<18}"
              f"{'orphan(C/P)':<14}{'fixed-sample tok(C/P)':<24}")
    print(header)
    print("-" * len(header))
    for lang_code in result.lang_codes:
        fert = f"{result.per_lang_cbpe_fertility[lang_code]:.3f}/{result.per_lang_plain_fertility[lang_code]:.3f}"
        bpt = f"{result.per_lang_cbpe_bytes_per_token[lang_code]:.2f}/{result.per_lang_plain_bytes_per_token[lang_code]:.2f}"
        orphan = f"{result.per_lang_cbpe_orphan_tokens[lang_code]}/{result.per_lang_plain_orphan_tokens[lang_code]}"
        fixed = (f"{result.fixed_sample_cbpe_tokens.get(lang_code, 0)}/"
                 f"{result.fixed_sample_plain_tokens.get(lang_code, 0)} "
                 f"(of {result.fixed_sample_chars.get(lang_code, 0)} chars)")
        print(f"{lang_code:<6}{fert:<18}{bpt:<18}{orphan:<14}{fixed:<24}")


def append_multilingual_segmentation_samples(path: str, results_by_vocab: Dict[int, MultilingualEvalResult]) -> None:
    """Append the shared-tokenizer segmentation samples to the existing
    per-language segmentation file (opened in append mode -- write the
    per-language section first)."""
    with open(path, "a", encoding="utf-8") as f:
        for vsize, result in results_by_vocab.items():
            for lang_code in result.lang_codes:
                f.write("=" * 80 + "\n")
                f.write(f"MULTILINGUAL shared tokenizer  |  lang: {lang_code}  |  vocab_size={vsize}\n")
                f.write("=" * 80 + "\n\n")
                samples = result.segmentation_samples.get(lang_code, [])
                if not samples:
                    f.write("(no samples)\n\n")
                    continue
                for i, (original, cbpe_tokens, plain_tokens) in enumerate(samples, 1):
                    f.write(f"[{i}]\n")
                    f.write(f"ORIGINAL : {original}\n")
                    f.write(f"CBPE     : {' | '.join(cbpe_tokens)}\n")
                    f.write(f"PLAIN BPE: {' | '.join(plain_tokens)}\n\n")


# ==========================================================================
# 7. CLI: original toy demo, or full Sangraha fertility evaluation
# ==========================================================================

def run_demo() -> None:
    """Original toy walkthrough: CBPE vs. plain BPE on a tiny Hindi corpus."""
    corpus = [
        "नमस्ते, आप कैसे हैं?",
        "मुझे हिंदी सीखना अच्छा लगता है।",
        "यह एक उदाहरण वाक्य है।",
        "भारत एक विशाल देश है।",
        "मैं हर दिन किताबें पढ़ता हूँ।",
        "कृपया मुझे माफ़ करें।",
        "विद्यालय में बच्चे पढ़ते हैं।",
        "सूरज पूरब से उगता है।",
        "हमें मिलकर काम करना चाहिए।",
        "धन्यवाद और शुभकामनाएँ।",
    ] * 50

    virama = SCRIPT_REGISTRY["devanagari"]["virama"]
    bad_leading_chars = list(SCRIPT_REGISTRY["devanagari"]["matras"]) + [virama]

    cbpe = ConstrainedBPETokenizer.for_language("hin", conjunct_discovery_corpus=corpus)
    print("=" * 70)
    print("Training Constrained BPE (CBPE) -- matras + conjuncts protected")
    print("=" * 70)
    cbpe.train_from_iterator(corpus, vocab_size=400, min_frequency=2)
    cbpe_vocab_tokens = list(cbpe.get_human_readable_vocab().keys())
    cbpe_violations = find_orphan_tokens(cbpe_vocab_tokens, bad_leading_chars)
    print(f"Vocab size: {len(cbpe_vocab_tokens)}")
    print(f"Tokens starting with a bare vowel sign or virama: {len(cbpe_violations)}")

    print()
    print("=" * 70)
    print("Training plain/standard BPE (no constraint) for comparison")
    print("=" * 70)
    plain = train_plain_bpe(corpus, vocab_size=400, min_frequency=2)
    plain_vocab_tokens = list(plain.get_vocab().keys())
    plain_violations = find_orphan_tokens(plain_vocab_tokens, bad_leading_chars)
    print(f"Vocab size: {len(plain_vocab_tokens)}")
    print(f"Tokens starting with a bare vowel sign or virama: {len(plain_violations)}")
    if plain_violations:
        print("  ->", plain_violations[:10])

    print()
    print("=" * 70)
    print("Encode: an unseen word, forcing sub-word fallback")
    print("=" * 70)
    oov_word = "अच्छालय"
    _, cbpe_tokens = cbpe.encode(oov_word)
    plain_tokens = plain.encode(oov_word).tokens
    print("Input:            ", oov_word)
    print("CBPE tokens:      ", cbpe_tokens)
    print("Plain BPE tokens: ", plain_tokens)


def _load_texts_for_lang(lang_code: str, args) -> List[str]:
    if args.source == "hub":
        return load_sangraha_texts(lang_code, subset=args.subset, max_docs=args.max_docs)
    if not args.data_dir:
        raise ValueError("--data-dir is required when --source local")
    candidate_dir = os.path.join(args.data_dir, lang_code)
    if os.path.isdir(candidate_dir):
        return load_local_texts(candidate_dir, max_docs=args.max_docs)
    for ext in (".jsonl", ".json", ".txt"):
        fp = os.path.join(args.data_dir, lang_code + ext)
        if os.path.exists(fp):
            return load_local_texts(fp, max_docs=args.max_docs)
    raise FileNotFoundError(f"No data found for '{lang_code}' under {args.data_dir}")


def _cache_filename(lang_code: str, args) -> str:
    """Cache filename encodes source/subset/max_docs, so different settings
    never collide on (or silently reuse) the wrong cached sample."""
    tag = f"hub-{args.subset}" if args.source == "hub" else "local"
    return f"{lang_code}__{tag}__max{args.max_docs}.jsonl"


def load_or_cache_texts(lang_code: str, args) -> List[str]:
    """Load a language's text sample, writing it to `--cache-dir` the first
    time so subsequent runs reuse the exact same sample instead of re-fetching
    (re-streaming from the Hub, or re-reading+re-sampling local parquet/jsonl).
    """
    if getattr(args, "no_cache", False):
        return _load_texts_for_lang(lang_code, args)

    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, _cache_filename(lang_code, args))

    if os.path.exists(cache_path):
        texts = load_local_texts(cache_path)
        print(f"  using cached sample: {cache_path} ({len(texts)} docs)")
        return texts

    texts = _load_texts_for_lang(lang_code, args)
    with open(cache_path, "w", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            f.write(json.dumps({"doc_id": f"{lang_code}-{i}", "text": text}, ensure_ascii=False) + "\n")
    print(f"  fetched {len(texts)} docs, cached -> {cache_path}")
    return texts


def _combined_cache_filename(lang_codes: Sequence[str], args) -> str:
    tag = f"hub-{args.subset}" if args.source == "hub" else "local"
    langs_tag = "-".join(sorted(lang_codes))
    return f"combined__{langs_tag}__{tag}__max{args.max_docs}.jsonl"


def write_combined_corpus(path: str, texts_by_lang: Dict[str, Sequence[str]]) -> None:
    """Write the pooled multilingual corpus to one file, with each record
    tagged by language -- so it can be loaded back into a per-language dict."""
    with open(path, "w", encoding="utf-8") as f:
        for lang_code, texts in texts_by_lang.items():
            for i, text in enumerate(texts):
                f.write(json.dumps({"lang": lang_code, "doc_id": f"{lang_code}-{i}", "text": text}, ensure_ascii=False) + "\n")


def load_combined_corpus(path: str) -> Dict[str, List[str]]:
    """Load a combined multilingual corpus file back into {lang_code: [texts]}."""
    texts_by_lang: Dict[str, List[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            texts_by_lang.setdefault(record["lang"], []).append(record["text"])
    return texts_by_lang


def load_or_cache_combined_corpus(
    lang_codes: Sequence[str],
    texts_by_lang: Dict[str, Sequence[str]],
    args,
) -> Dict[str, List[str]]:
    """Cache the exact pooled multilingual corpus (with language tags) as one
    file, so a *later* run can load precisely the same combined dataset back
    out -- without re-fetching or re-pooling each language individually, and
    independent of whether the individual per-language caches still exist.
    """
    if getattr(args, "no_cache", False):
        return {lc: list(texts_by_lang[lc]) for lc in lang_codes}

    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    combined_path = os.path.join(cache_dir, _combined_cache_filename(lang_codes, args))

    if os.path.exists(combined_path):
        loaded = load_combined_corpus(combined_path)
        total = sum(len(v) for v in loaded.values())
        print(f"  using cached combined corpus: {combined_path} ({total} docs, {len(loaded)} languages)")
        return loaded

    selected = {lc: list(texts_by_lang[lc]) for lc in lang_codes}
    write_combined_corpus(combined_path, selected)
    total = sum(len(v) for v in selected.values())
    print(f"  wrote combined corpus -> {combined_path} ({total} docs, {len(selected)} languages)")
    return selected


def run_sangraha_eval(args) -> None:
    if args.langs == "all":
        lang_codes = [code for code, script in LANG_TO_SCRIPT.items() if script is not None]
    else:
        lang_codes = [c.strip() for c in args.langs.split(",") if c.strip()]

    vocab_sizes = (
        [int(v.strip()) for v in args.vocab_sweep.split(",") if v.strip()]
        if args.vocab_sweep else [args.vocab_size]
    )
    protect_conjuncts = not args.no_conjuncts

    # rows[lang_code][vocab_size] = LanguageEvalResult
    rows: Dict[str, Dict[int, LanguageEvalResult]] = {}
    texts_by_lang: Dict[str, List[str]] = {}
    for lang_code in lang_codes:
        print(f"\n--- {lang_code} ---")
        try:
            texts = load_or_cache_texts(lang_code, args)
        except Exception as exc:
            print(f"  skipped ({type(exc).__name__}: {exc})")
            continue
        print(f"  loaded {len(texts)} documents")
        texts_by_lang[lang_code] = texts

        rows[lang_code] = {}
        for vsize in vocab_sizes:
            try:
                result = evaluate_language(
                    lang_code, texts,
                    vocab_size=vsize,
                    min_frequency=args.min_frequency,
                    eval_fraction=args.eval_fraction,
                    protect_conjuncts=protect_conjuncts,
                    n_segmentation_samples=args.n_segmentation_samples,
                    fixed_sample_chars=args.fixed_sample_chars,
                )
            except Exception as exc:
                print(f"  vocab_size={vsize}: evaluation failed ({type(exc).__name__}: {exc})")
                continue
            rows[lang_code][vsize] = result
            print(f"  vocab_size={vsize:<6} fertility -- CBPE: {result.cbpe_fertility:.3f}  "
                  f"Plain BPE: {result.plain_fertility:.3f}")

    all_results = [r for per_lang in rows.values() for r in per_lang.values()]
    if not all_results:
        print("\nNo languages produced results.")
        return

    print()
    print("=" * 70)
    if len(vocab_sizes) > 1:
        print(f"Fertility vs. vocab size (C = CBPE, P = Plain BPE), conjuncts={'on' if protect_conjuncts else 'off'}")
        print("=" * 70)
        header = f"{'lang':<6}" + "".join(f"{('@'+str(v)):<16}" for v in vocab_sizes)
        print(header)
        print("-" * len(header))
        for lang_code in lang_codes:
            if lang_code not in rows:
                continue
            cells = []
            for v in vocab_sizes:
                r = rows[lang_code].get(v)
                cells.append(f"{r.cbpe_fertility:.2f}/{r.plain_fertility:.2f}" if r else "  -  ")
            print(f"{lang_code:<6}" + "".join(f"{c:<16}" for c in cells))
    else:
        print(f"Fertility comparison (C = CBPE, P = Plain BPE), conjuncts={'on' if protect_conjuncts else 'off'}")
        print("=" * 70)
        print_comparison_table(all_results)

    if args.csv_out:
        import csv
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "lang_code", "script", "vocab_size", "n_train_docs", "n_eval_docs",
                "cbpe_vocab_size", "plain_vocab_size",
                "cbpe_fertility", "plain_fertility",
                "cbpe_bytes_per_token", "plain_bytes_per_token",
                "cbpe_orphan_matra_tokens", "plain_orphan_matra_tokens",
                "fixed_sample_chars", "fixed_sample_bytes",
                "fixed_sample_cbpe_tokens", "fixed_sample_plain_tokens",
            ])
            for lang_code, per_size in rows.items():
                for vsize, r in per_size.items():
                    writer.writerow([
                        r.lang_code, r.script, vsize, r.n_train_docs, r.n_eval_docs,
                        r.cbpe_vocab_size, r.plain_vocab_size,
                        f"{r.cbpe_fertility:.4f}", f"{r.plain_fertility:.4f}",
                        f"{r.cbpe_bytes_per_token:.4f}", f"{r.plain_bytes_per_token:.4f}",
                        r.cbpe_orphan_matra_tokens, r.plain_orphan_matra_tokens,
                        r.fixed_sample_chars, r.fixed_sample_bytes,
                        r.fixed_sample_cbpe_tokens, r.fixed_sample_plain_tokens,
                    ])
        print(f"\nWrote {args.csv_out}")

    if args.n_segmentation_samples > 0:
        write_segmentation_samples(args.segmentation_out, rows)
        print(f"Wrote original-vs-segmented text samples -> {args.segmentation_out}")

    if args.multilingual:
        usable_langs = [lc for lc in lang_codes if lc in texts_by_lang]
        if len(usable_langs) < 2:
            print("\n[multilingual] need at least 2 successfully-loaded languages, skipping.")
            return

        print()
        print("=" * 70)
        print(f"Multilingual: one shared tokenizer pooled across {', '.join(usable_langs)}")
        print("=" * 70)
        combined_texts_by_lang = load_or_cache_combined_corpus(usable_langs, texts_by_lang, args)
        multi_by_vocab: Dict[int, MultilingualEvalResult] = {}
        for vsize in vocab_sizes:
            try:
                m_result = evaluate_multilingual(
                    usable_langs, combined_texts_by_lang,
                    vocab_size=vsize,
                    min_frequency=args.min_frequency,
                    eval_fraction=args.eval_fraction,
                    protect_conjuncts=protect_conjuncts,
                    n_segmentation_samples=args.n_segmentation_samples,
                    fixed_sample_chars=args.fixed_sample_chars,
                )
            except Exception as exc:
                print(f"  vocab_size={vsize}: multilingual evaluation failed ({type(exc).__name__}: {exc})")
                continue
            multi_by_vocab[vsize] = m_result
            print(f"\n-- vocab_size={vsize} --")
            print_multilingual_table(m_result)

        if args.multilingual_csv_out and multi_by_vocab:
            import csv
            with open(args.multilingual_csv_out, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "vocab_size", "lang_code", "cbpe_vocab_size", "plain_vocab_size",
                    "cbpe_fertility", "plain_fertility",
                    "cbpe_bytes_per_token", "plain_bytes_per_token",
                    "cbpe_orphan_matra_tokens", "plain_orphan_matra_tokens",
                    "overall_cbpe_fertility", "overall_plain_fertility",
                    "overall_cbpe_bytes_per_token", "overall_plain_bytes_per_token",
                    "cbpe_fertility_fairness_ratio", "plain_fertility_fairness_ratio",
                    "cbpe_bpt_fairness_ratio", "plain_bpt_fairness_ratio",
                    "fixed_sample_chars", "fixed_sample_cbpe_tokens", "fixed_sample_plain_tokens",
                ])
                for vsize, m_result in multi_by_vocab.items():
                    for lang_code in m_result.lang_codes:
                        writer.writerow([
                            vsize, lang_code, m_result.cbpe_vocab_size, m_result.plain_vocab_size,
                            f"{m_result.per_lang_cbpe_fertility[lang_code]:.4f}",
                            f"{m_result.per_lang_plain_fertility[lang_code]:.4f}",
                            f"{m_result.per_lang_cbpe_bytes_per_token[lang_code]:.4f}",
                            f"{m_result.per_lang_plain_bytes_per_token[lang_code]:.4f}",
                            m_result.per_lang_cbpe_orphan_tokens[lang_code],
                            m_result.per_lang_plain_orphan_tokens[lang_code],
                            f"{m_result.overall_cbpe_fertility:.4f}",
                            f"{m_result.overall_plain_fertility:.4f}",
                            f"{m_result.overall_cbpe_bytes_per_token:.4f}",
                            f"{m_result.overall_plain_bytes_per_token:.4f}",
                            f"{m_result.cbpe_fertility_fairness_ratio:.4f}",
                            f"{m_result.plain_fertility_fairness_ratio:.4f}",
                            f"{m_result.cbpe_bpt_fairness_ratio:.4f}",
                            f"{m_result.plain_bpt_fairness_ratio:.4f}",
                            m_result.fixed_sample_chars.get(lang_code, 0),
                            m_result.fixed_sample_cbpe_tokens.get(lang_code, 0),
                            m_result.fixed_sample_plain_tokens.get(lang_code, 0),
                        ])
            print(f"\nWrote {args.multilingual_csv_out}")

        if args.n_segmentation_samples > 0 and multi_by_vocab:
            append_multilingual_segmentation_samples(args.segmentation_out, multi_by_vocab)
            print(f"Appended multilingual segmentation samples -> {args.segmentation_out}")


def _build_argparser():
    import argparse
    p = argparse.ArgumentParser(description="Constrained BPE (CBPE): demo, or Sangraha fertility evaluation")
    p.add_argument("--mode", choices=["demo", "sangraha"], default="demo",
                   help="'demo': original toy Hindi CBPE-vs-BPE walkthrough. "
                        "'sangraha': train+evaluate fertility across real Sangraha languages.")
    p.add_argument("--source", choices=["hub", "local"], default="hub",
                   help="[sangraha mode] 'hub' streams from huggingface.co/datasets/ai4bharat/sangraha "
                        "(needs network + `pip install datasets`); 'local' reads --data-dir.")
    p.add_argument("--data-dir", default=None,
                   help="[sangraha mode, --source local] root dir; expects <data-dir>/<lang_code>/*.parquet "
                        "or <data-dir>/<lang_code>.jsonl|.txt")
    p.add_argument("--subset", default="verified", choices=["verified", "unverified", "synthetic"],
                   help="[sangraha mode, --source hub] which Sangraha subset to use")
    p.add_argument("--langs", default="hin,ben,tam,tel,brx,kan,asm,mal,guj,npi,ori,san",
                   help="[sangraha mode] comma-separated Sangraha language codes, or 'all'")
    p.add_argument("--max-docs", type=int, default=3000, help="[sangraha mode] max documents per language")
    p.add_argument("--cache-dir", default="./sangraha_cache",
                   help="[sangraha mode] where sampled documents get cached on first fetch; reused "
                        "automatically on later runs with the same --source/--subset/--max-docs")
    p.add_argument("--no-cache", action="store_true",
                   help="[sangraha mode] always re-fetch, ignoring/not writing the on-disk sample cache")
    p.add_argument("--vocab-size", type=int, default=8000, help="[sangraha mode] target vocab size, both tokenizers")
    p.add_argument("--vocab-sweep", default=None,
                   help="[sangraha mode] comma-separated vocab sizes to sweep, e.g. '4000,8000,16000,32000' "
                        "(overrides --vocab-size; reports fertility at each size)")
    p.add_argument("--no-conjuncts", action="store_true",
                   help="[sangraha mode] disable consonant-conjunct (virama) protection, leaving only "
                        "the original base+matra CBPE constraint")
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--eval-fraction", type=float, default=0.1, help="fraction of docs held out for fertility eval")
    p.add_argument("--csv-out", default=None, help="optional path to write the comparison table as CSV")
    p.add_argument("--n-segmentation-samples", type=int, default=10,
                   help="[sangraha mode] number of held-out examples per (lang, vocab_size) to dump as "
                        "original-vs-segmented text; set 0 to skip writing this file entirely")
    p.add_argument("--fixed-sample-chars", type=int, default=1000,
                   help="[sangraha mode] size (in characters) of the fixed held-out text chunk used to "
                        "report absolute token counts (sequence length), not just ratios")
    p.add_argument("--segmentation-out", default="segmentation_samples.txt",
                   help="[sangraha mode] path to write the original-vs-segmented text samples to")
    p.add_argument("--multilingual", action="store_true",
                   help="[sangraha mode] also pool training text across all --langs into one shared "
                        "CBPE + one shared plain-BPE tokenizer (cluster protection spans every script "
                        "present), and report fertility back out per language against that shared vocab")
    p.add_argument("--multilingual-csv-out", default=None,
                   help="[sangraha mode, --multilingual] optional path to write the multilingual "
                        "per-language results as CSV")
    return p


if __name__ == "__main__":
    cli_args = _build_argparser().parse_args()
    if cli_args.mode == "demo":
        run_demo()
    else:
        run_sangraha_eval(cli_args)