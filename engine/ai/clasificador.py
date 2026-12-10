"""Clasificador retórico de oraciones científicas en CPU (entrenado en 187,650 oraciones etiquetadas
de PubMed 20k RCT + AllenAI CSAbstruct, más 144 anclas sintéticas) + descompositor de afirmaciones + conector opcional
a Ollama local (127.0.0.1:11434) para Deslinde Final."""
from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.ai.entrenar_clasificador import (
    BACKGROUND_CUE_RE,
    BOILERPLATE_RE,
    CLASSES,
    FUTURE_OR_LIMITATION_RE,
    JSON_META_PATH,
    METHOD_CUE_RE,
    NATIVE_CLASSES,
    NPZ_MODEL_PATH,
    NULL_RESULT_RE,
    OBJECTIVE_CUE_RE,
    OWN_CLAIM_CUE_RE,
    RESULT_VERBS_RE,
    STAT_MARKER_RE,
    TRAILING_CITATION_RE,
    extract_ngrams,
    structural_features,
    train_and_export,
)

MODEL_PATH = JSON_META_PATH

COMPARATIVE_CLAUSE_RE = re.compile(
    r"(?:,\s*(?:outperforming|improving\s+over|surpassing|exceeding|better\s+than|at\s+less\s+than|"
    r"a\s+small\s+fraction\s+of|establishing\s+a\s+new\s+[^,.]+|compared\s+with\s+previously\s+published)[^.]*|"
    r"\b(?:outperform\w*|surpass\w*)\s+(?:all\s+|the\s+)?(?:existing|previous(?:ly)?|prior)\s+[^.;]+)",
    re.I,
)

EXPERIMENTAL_PROCEDURE_RE = re.compile(
    r"\b(?:incubated|centrifuged|washed|fixed|stained|diluted|resuspended|treated|loaded|mounted|cut|homogenized|blocked|probed|extracted|"
    r"electrophoresed|transferred\s+to\s+(?:a|the)|added\s+to\s+(?:a|the)|"
    r"at\s+room\s+temperature|for\s+\d+(?:\.\d+)?\s*(?:min|minutes|hours?|hr)\b)",
    re.I,
)

ANALYTIC_METHOD_RE = re.compile(
    r"\b(?:we\s+(?:applied|used|calculated|compared|fit|fitted|modeled|modelled)|to\s+compare)\b.{0,140}"
    r"\b(?:statistic|statistical\s+test|method|protocol|analysis|assay|"
    r"(?:logistic|linear|poisson|ordinal|multivariable|multivariate|mixed.effects|generalized\s+linear)\s+regression|"
    r"cox(?:\s+proportional\s+hazards)?\s+(?:model|regression)|kaplan.meier|anova|chi.square|fisher['’]?s\s+exact)\b",
    re.I,
)
INFERENCE_BACKGROUND_RE = re.compile(
    rf"(?:{BACKGROUND_CUE_RE.pattern})|"
    r"\bprevious\s+(?:studies|work|research)\s+(?:have\s+)?(?:reported|identified|implicated|associated|described|studied)\b|"
    r"\b(?:the\s+)?disease\s+remains\s+(?:a|the)\s+leading\s+cause\b",
    re.I,
)
INFERENCE_BOILERPLATE_RE = re.compile(
    rf"(?:{BOILERPLATE_RE.pattern})|"
    r"\b(?:the\s+)?(?:complete\s+)?(?:data\s*set|dataset|code|materials?)\s+(?:is|are)\s+available\b|"
    r"\berror\s+bars?\s+(?:represent|indicate|show)\b",
    re.I,
)
METHOD_CONFIRMATION_RE = re.compile(
    r"\b(?:diagnosis|disease\s+status|sample\s+identity)\b.{0,100}\bconfirmed\s+by\b.{0,50}\b(?:examination|review|testing|assay)\b",
    re.I,
)
# Frases de propuesta de sistema/arquitectura/objetivo típicas de computación/ML sin resultado empírico propio
CS_PROPOSAL_OR_GOAL_RE = re.compile(
    r"(?:^\s*(?:in\s+this\s+(?:paper|work|study|article),?\s*)?(?:we|this\s+(?:paper|work|study))\s+"
    r"(?:propose|present|introduce|formulate|design|develop|describe|address|consider|investigate|study|tackle|explore|focus\s+on)\b|"
    r"\b(?:the|our)\s+(?:proposed|novel)\s+(?:method|framework|architecture|algorithm|system|approach|model)\s+"
    r"(?:consists\s+of|uses|employs|is\s+based\s+on|combines|takes)\b|"
    r"^\s*(?:specifically|moreover|to\s+this\s+end|to\s+address\s+this),?\s+we\s+(?:propose|introduce|design|formulate|employ|use)\b)",
    re.I,
)
EMPIRICAL_OUTCOME_CUE_RE = re.compile(
    r"\b(?:outperform\w*|achiev\w*|attain\w*|improv\w*|accuracy|f1|bleu|auc|roc|precision|recall|"
    r"error\s+rate|mse|rmse|mae|loss|latency|speedup|p\s*[<>=]|significantly|superior|worse|better\s+than|"
    r"experimental\s+results|results\s+(?:show|demonstrate|indicate))\b|\d+(?:\.\d+)?\s*%",
    re.I,
)


@dataclass
class ClassifiedSentence:
    text: str
    page: int
    section: str
    role: str  # finding | background | method | other
    finding_prob: float
    has_quantitative_core: bool
    is_null_or_negative: bool
    measurable_core: str
    comparative_clause: str


class ScientificSentenceClassifier:
    """Inferencia en CPU (NumPy puro) sobre pesos entrenados en PubMed 20k RCT + CSAbstruct."""

    def __init__(self, model_path: Path = MODEL_PATH):
        npz_path = model_path.with_suffix(".npz")
        if not model_path.is_file() or not npz_path.is_file():
            train_and_export(model_path)
        self.meta = json.loads(model_path.read_text(encoding="utf-8"))
        self.inference_calls = 0
        data = np.load(npz_path, allow_pickle=False)
        self.arch = str(data["arch"])
        vocab_list = data["vocab"].tolist()
        self.vocab_idx: dict[str, int] = {g: i for i, g in enumerate(vocab_list)}
        self.idf = data["idf"].astype(np.float32)
        self.n_struct = len(structural_features("test"))

        if self.arch == "mlp":
            self.W1 = data["W1"].astype(np.float32)
            self.b1 = data["b1"].astype(np.float32)
            self.W2 = data["W2"].astype(np.float32)
            self.b2 = data["b2"].astype(np.float32)
            self.W = None
        else:
            self.W = data["W"].astype(np.float32)
            self.W1 = self.b1 = self.W2 = self.b2 = None

    def predict_native_proba(self, sentence: str, section: str = "Text", rel_pos: float = 0.25) -> dict[str, float]:
        self.inference_calls += 1
        s_vec = np.array(structural_features(sentence, section, rel_pos), dtype=np.float32)
        counts: Counter[int] = Counter()
        for g in extract_ngrams(sentence):
            j = self.vocab_idx.get(g)
            if j is not None:
                counts[j] += 1

        if self.arch == "mlp":
            # Multiplicación dispersa directa sin construir vector denso de 45,000 ceros (<0.1 ms por oración)
            hidden = s_vec @ self.W1[:self.n_struct] + self.b1
            if counts:
                idxs = list(counts.keys())
                tf_idf = np.array([(1.0 + math.log(counts[j])) * float(self.idf[j]) for j in idxs], dtype=np.float32)
                norm = float(np.linalg.norm(tf_idf))
                if norm > 0:
                    tf_idf = (tf_idf / norm) * 1.6
                feat_rows = [self.n_struct + j for j in idxs]
                hidden = hidden + (tf_idf @ self.W1[feat_rows])
            np.maximum(hidden, 0.0, out=hidden)
            logits = hidden @ self.W2 + self.b2
        else:
            logits = s_vec @ self.W[:self.n_struct]
            if counts:
                idxs = list(counts.keys())
                tf_idf = np.array([(1.0 + math.log(counts[j])) * float(self.idf[j]) for j in idxs], dtype=np.float32)
                norm = float(np.linalg.norm(tf_idf))
                if norm > 0:
                    tf_idf = (tf_idf / norm) * 1.6
                feat_rows = [self.n_struct + j for j in idxs]
                logits = logits + (tf_idf @ self.W[feat_rows])

        logits = logits - logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return {cls: float(probs[i]) for i, cls in enumerate(NATIVE_CLASSES)}

    def predict_proba(self, sentence: str, section: str = "Text", rel_pos: float = 0.25) -> dict[str, float]:
        native = self.predict_native_proba(sentence, section, rel_pos)
        return {
            "finding": native["result"] + native["conclusion"],
            "background": native["background"],
            "method": native["method"],
            "other": native["other"],
        }

    def classify(self, sentence: str, page: int, total_pages: int, section: str = "Text") -> ClassifiedSentence:
        if not sentence.strip():
            return ClassifiedSentence(
                text=sentence,
                page=page,
                section=section,
                role="other",
                finding_prob=0.0,
                has_quantitative_core=False,
                is_null_or_negative=False,
                measurable_core="",
                comparative_clause="",
            )
        rel_pos = min(1.0, max(0.0, (page - 0.5) / max(1, total_pages)))
        native = self.predict_native_proba(sentence, section, rel_pos)
        probs = {
            "finding": native["result"] + native["conclusion"],
            "background": native["background"],
            "method": native["method"],
            "other": native["other"],
        }
        role = max(probs, key=probs.get)
        # Pondera más los resultados empíricos directos que las conclusiones discursivas generales al ordenar candidatos
        finding_p = native["result"] + 0.80 * native["conclusion"]

        # Guardarraíles deterministas complementarios para estructura de manuscrito completo (PDF):
        explicit_method = bool(re.match(r"^\s*(?:materials?\s+and\s+)?methods?\b", sentence, re.I))
        explicit_result = bool(OWN_CLAIM_CUE_RE.search(sentence) or RESULT_VERBS_RE.search(sentence) or NULL_RESULT_RE.search(sentence))
        experimental_procedure = bool(EXPERIMENTAL_PROCEDURE_RE.search(sentence) or METHOD_CUE_RE.search(sentence))

        if explicit_method or METHOD_CONFIRMATION_RE.search(sentence) or ANALYTIC_METHOD_RE.search(sentence):
            role = "method"
            finding_p *= 0.05
        elif CS_PROPOSAL_OR_GOAL_RE.search(sentence) and not EMPIRICAL_OUTCOME_CUE_RE.search(sentence) and not STAT_MARKER_RE.search(sentence):
            role = "method" if re.search(r"\b(architecture|algorithm|framework|consists|employs|combines|propose|formulate)\b", sentence, re.I) else "background"
            finding_p *= 0.08
        elif experimental_procedure and not explicit_result:
            role = "method"
            finding_p *= 0.05
        elif OBJECTIVE_CUE_RE.search(sentence) and not STAT_MARKER_RE.search(sentence):
            role = "background"
            finding_p *= 0.08
        elif INFERENCE_BOILERPLATE_RE.search(sentence) or (FUTURE_OR_LIMITATION_RE.search(sentence) and not STAT_MARKER_RE.search(sentence)):
            role = "other"
            finding_p *= 0.10
        elif INFERENCE_BACKGROUND_RE.search(sentence) and not OWN_CLAIM_CUE_RE.search(sentence) and not STAT_MARKER_RE.search(sentence):
            role = "background"
            finding_p *= 0.10

        if TRAILING_CITATION_RE.search(sentence) and not OWN_CLAIM_CUE_RE.search(sentence) and not STAT_MARKER_RE.search(sentence):
            role = "background"
            finding_p *= 0.20

        measurable_core, comp_clause = decompose_compound_claim(sentence)
        return ClassifiedSentence(
            text=sentence,
            page=page,
            section=section,
            role=role,
            finding_prob=round(min(1.0, finding_p), 4),
            has_quantitative_core=bool(STAT_MARKER_RE.search(sentence) or re.search(r"\d", sentence)),
            is_null_or_negative=bool(NULL_RESULT_RE.search(sentence)),
            measurable_core=measurable_core,
            comparative_clause=comp_clause,
        )


def decompose_compound_claim(sentence: str) -> tuple[str, str]:
    """Separa la medición empírica verificable en tablas/datos de las cláusulas comparativas externas."""
    m = COMPARATIVE_CLAUSE_RE.search(sentence)
    if not m:
        return sentence.strip(), ""
    comp = m.group(0).strip(" ,;.")
    core = (sentence[:m.start()] + sentence[m.end():]).strip(" ,;")
    if not core.endswith("."):
        core += "."
    if len(core) < 20:
        return sentence.strip(), ""
    return core, comp


def ollama_ready(model: str) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as r:
            avail = {m["name"] for m in json.load(r).get("models", [])}
        return model in avail or f"{model}:latest" in avail
    except Exception:
        return False


def ollama_filter_indices(sentences: list[str], model: str) -> set[int]:
    schema = {
        "type": "object",
        "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
        "required": ["ids"],
    }
    payload = {
        "model": model,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_predict": 300},
        "system": (
            "Select sentence IDs that state empirical results or findings of THIS study "
            "(including negative/null findings). Exclude background literature, methods, and metadata. "
            "Return only JSON with integer ids."
        ),
        "prompt": "\n".join(f"{i}: {s}" for i, s in enumerate(sentences)),
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        resp = json.load(r)
    ids = json.loads(resp["response"]).get("ids", [])
    return {i for i in ids if isinstance(i, int) and 0 <= i < len(sentences)}
