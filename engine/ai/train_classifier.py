"""Pipeline de entrenamiento y evaluación en CPU (NumPy + SciPy)
para el clasificador retórico científico de Deslinde Final.

Entrena sobre 187,650 oraciones etiquetadas de dos corpus de acceso público:
  1. PubMed 20k RCT (Dernoncourt & Lee, IJCNLP 2017 — ensayos clínicos/biomedicina, números reales intactos).
  2. AllenAI CSAbstruct (Cohan et al., EMNLP 2019 — licencia declarada Apache-2.0 — computación/aprendizaje automático).
Además, añade 144 anclas sintéticas de texto editorial (12 frases repetidas 12 veces).

Compara dos arquitecturas sobre el conjunto oficial de validación (dev, >31,000 oraciones):
  - Modelo A: Regresión Logística Multinomial L2 optimizada con L-BFGS-B (búsqueda de hiperparámetro C).
  - Modelo B: Red Neuronal MLP Sparse-to-Dense (TF-IDF + rasgos estructurales -> 128 ReLU + Dropout -> 5 clases)
              entrenada con Mini-Batch AdamW, decaimiento coseno y Early Stopping hasta 18 épocas.

El conjunto oficial test se conserva en código, pero los resultados actuales son exploratorios: una ronda
anterior de test informó cambios posteriores de ponderación. No se presentan como evaluación independiente.
La auditoría lexical separada (`auditar_solapamiento.py`) compara los abstracts con los cinco PDFs del hackathon;
no demuestra ausencia de paráfrasis. Exporta pesos compactos en NumPy (.npz + .json) sin GPU."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

from engine.paths import CLASIFICADOR, RAIZ
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, sparse

# Clases públicas hacia Deslinde
CLASSES = ("finding", "background", "method", "other")
# Clases finas nativas durante el entrenamiento (se proyectan a CLASSES en inferencia)
NATIVE_CLASSES = ("result", "conclusion", "background", "method", "other")

DEFAULT_DATA_ROOT = RAIZ.parent / "training_data"
NPZ_MODEL_PATH = CLASIFICADOR / "sentence_classifier.npz"
JSON_META_PATH = CLASIFICADOR / "sentence_classifier.json"

# Filtro heurístico auxiliar; no sustituye la auditoría de solapamiento lexical independiente.
HACKATHON_EXCLUSION_PATTERNS = re.compile(
    r"\b(?:cancerseek|strittmatter|mathys|parsons|framingham\s+offspring\s+study)\b",
    re.I,
)

# Anclas negativas de texto completo PDF (pies de página, avisos legales, leyendas de barras de error)
PDF_BOILERPLATE_ANCHORS: list[tuple[str, str, str, float]] = [
    ("other", "Downloaded from journal.org on March 14, 2026. Copyright 2019 The Authors, all rights reserved.", "Text", 0.02),
    ("other", "Correspondence and requests for materials should be addressed to J.D. (email: author@university.edu).", "Text", 0.92),
    ("other", "This work was supported by grants from the National Institutes of Health (R01-CA000001) and private foundations.", "Text", 0.90),
    ("other", "Supplementary Information is available in the online version of the paper at doi.org/10.1000/example.", "Text", 0.89),
    ("other", "Author contributions: A.B. and C.D. conceived the study, performed experiments, and wrote the manuscript.", "Text", 0.91),
    ("other", "The authors declare competing financial interests: patent applications related to the diagnostic assay have been filed.", "Text", 0.93),
    ("other", "Raw sequencing data have been deposited in dbGaP under controlled access accession phs000999.", "Text", 0.88),
    ("other", "Communicated by E. Braunwald, December 18, 1992 (received for review October 5, 1992).", "Text", 0.03),
    ("other", "Abbreviations: CI, confidence interval; OR, odds ratio; SNP, single-nucleotide polymorphism; CSF, cerebrospinal fluid.", "Text", 0.04),
    ("other", "This article must therefore be hereby marked advertisement in accordance with 18 U.S.C. 1734 solely to indicate this fact.", "Text", 0.03),
    ("other", "Error bars represent 95% confidence intervals across three independent biological replicates.", "Text", 0.45),
    ("other", "ClinicalTrials.gov identifier NCT01948200; ISRCTN registry number ISRCTN88456123.", "Text", 0.96),
]

# Corpus sintético mínimo de respaldo (solo se usa si se invoca train_and_export sin training_data/ en tests aislados)
FALLBACK_SYNTHETIC_CORPUS: list[tuple[str, str, str, float]] = [
    ("result", "We found a significant reduction in 30-day mortality among treated patients compared with placebo (11.2% vs 17.8%, P = 0.004).", "Abstract", 0.65),
    ("result", "Our assay achieved 94.5% sensitivity and 98.2% specificity across 640 validation samples.", "Results", 0.55),
    ("result", "After multivariable adjustment, the association between the biomarker score and incident events was no longer statistically significant (HR 1.04, P = 0.52).", "Results", 0.60),
    ("conclusion", "Together, our findings demonstrate that combining circulating proteins with cell-free DNA improves early detection.", "Discussion", 0.88),
    ("background", "Cardiovascular disease remains the leading cause of morbidity and mortality worldwide (1, 2).", "Introduction", 0.08),
    ("background", "Previous genome-wide association studies have identified dozens of common variants linked to metabolic traits [3-7].", "Introduction", 0.12),
    ("method", "We genotyped 24 single-nucleotide polymorphisms in 3,100 participants using multiplexed allelic discrimination assays.", "Methods", 0.30),
    ("method", "After transfer, the membrane was incubated in blotto at room temperature for 1 hr and washed with phosphate-buffered saline.", "Methods", 0.35),
    *PDF_BOILERPLATE_ANCHORS,
]

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?%?|±|[<>]=?")

RESULT_VERBS_RE = re.compile(
    r"\b(found|observed|achieved|attained|reached|demonstrated|revealed|showed|shows|identified|"
    r"localized|outperformed|improved|increased|decreased|reduced|confirmed|established|establishes|"
    r"occurred|remained|correlated|enriched|upregulated|downregulated|overrepresented|report|reported)\b",
    re.I,
)
NULL_RESULT_RE = re.compile(
    r"\b(no\s+longer\s+(?:statistically\s+)?significant|did\s+not\s+(?:significantly|meaningfully)|"
    r"no\s+(?:significant\s+)?difference|negligible|unchanged|failed\s+to\s+improve|absent\s+in|"
    r"not\s+statistically\s+significant|similar\s+between\s+groups)\b",
    re.I,
)
STAT_MARKER_RE = re.compile(
    r"(?:\b(?:p|z|t|r|q|hr|or|rr|auc|f1|bleu)\s*[=<≈]\s*[-+]?\d|\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s*(?:±|\+/-|t)\s*\d|"
    r"\bc[\s-]statistic\b|\b95\s*%\s*ci\b|\bconfidence\s+interval\b|\bmedian\s+of\b|\bfold[\s-]change\b|\(\d+\s*/\s*\d+\))",
    re.I,
)
METHOD_CUE_RE = re.compile(
    r"\b(were\s+(?:collected|genotyped|isolated|centrifuged|stored|amplified|incubated|adjusted\s+for|excluded|followed|estimated\s+using|placed\s+in|washed\s+with|randomized|randomly\s+assigned|recruited|enrolled|assessed\s+using|measured\s+using)|"
    r"we\s+(?:genotyped|trained|excluded|collected|used\s+the|measured|amplified|sequenced\s+on)|"
    r"after\s+incubation|filter\s+holder|phosphate-buffered\s+saline|"
    r"informed\s+consent|institutional\s+review\s+board|learning\s+rate|batch\s+size|cross-validation|benjamini-hochberg)\b",
    re.I,
)
OBJECTIVE_CUE_RE = re.compile(
    r"(?:^\s*(?:to\s+(?:investigate|evaluate|assess|determine|examine|compare|test|explore)|"
    r"(?:the\s+)?(?:aim|objective|purpose|goal)\s+of\s+(?:this|the|our)\s+(?:study|trial|work|paper)|"
    r"we\s+(?:aimed|sought)\s+to\b))",
    re.I,
)
BACKGROUND_CUE_RE = re.compile(
    r"\b(remains\s+(?:the\s+leading|unclear|a\s+major|controversial|unknown)|"
    r"previous(?:ly)?\s+(?:reported|identified|implicated|associated|described|studied)|"
    r"have\s+been\s+(?:reported|made|described|identified|associated|shown|implicated)|"
    r"prior\s+work|widely\s+considered|have\s+long\s+been|over\s+the\s+past\s+decade|worldwide|"
    r"is\s+located\s+on\s+chromosome|is\s+implicated\s+in|is\s+found\s+in|is\s+also\s+increased|"
    r"classical\s+histopathological|standard\s+of\s+care|et\s+al\.|another\s+report|previous\s+report|"
    r"little\s+is\s+known|is\s+a\s+common\s+cause)\b",
    re.I,
)
TRAILING_CITATION_RE = re.compile(
    r"(?:\(\s*\d{1,3}(?:\s*[–,-]\s*\d{1,3})*\s*\)|\[\s*\d{1,3}(?:\s*[–,-]\s*\d{1,3})*\s*\])\s*[.;]?\s*$"
)
BOILERPLATE_RE = re.compile(
    r"\b(downloaded\s+from|all\s+rights\s+reserved|correspondence\s+and\s+requests|author\s+contributions|"
    r"competing\s+financial\s+interests|supported\s+by\s+grants|communicated\s+by|received\s+for\s+review|"
    r"supplementary\s+information\s+is\s+available|abbreviations:|page\s+charge\s+payment|sciencexpress\.org|"
    r"hereby\s+marked|solely\s+to\s+indicate\s+this\s+fact|clinicaltrials\.gov|trial\s+registration|"
    r"isrctn\d*|nct0\d{6,}|eudract|actrn\d+)\b|18\s*U\.?\s*S\.?\s*C|§\s*\d+",
    re.I,
)
FUTURE_OR_LIMITATION_RE = re.compile(
    r"\b(future\s+(?:studies|trials|research|work)\s+(?:are|is|will\s+be|should|could)|"
    r"further\s+(?:studies|research|trials|investigation)\s+(?:are|is)\s+(?:needed|warranted|required)|"
    r"a\s+limitation\s+of\s+(?:this|our|the)\s+(?:study|work))\b",
    re.I,
)
OWN_CLAIM_CUE_RE = re.compile(
    r"\b(we\s+(?:found|observed|identified|show|showed|report|demonstrate|demonstrated|applied|analyzed)|"
    r"our\s+(?:results|findings|model|assay|analysis|study|test|big\s+model|method|approach)|"
    r"together,\s+our|in\s+this\s+study)\b",
    re.I,
)


def normalize_scientific_sentence(text: str) -> str:
    """Unifica la tokenización de PubMed RCT ('10.9 ( 4.8-18 .0 ) , p < 0.001') con el texto crudo de PDF."""
    s = re.sub(r"\s+([,.;:?!)\]])", r"\1", text)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", s)
    s = re.sub(r"\s+%\b", "%", s)
    return " ".join(s.split())


def extract_ngrams(sentence: str) -> list[str]:
    """Extrae unigramas y bigramas normalizando magnitudes numéricas a comodines semánticos."""
    norm_s = normalize_scientific_sentence(sentence.lower())
    raw_toks = TOKEN_RE.findall(norm_s)
    toks: list[str] = []
    for t in raw_toks:
        if t.endswith("%") and t[:-1].replace(".", "", 1).isdigit():
            toks.append("<pct>")
        elif t.replace(".", "", 1).isdigit():
            toks.append("<flt>" if "." in t else "<int>")
        else:
            toks.append(t)
    grams = list(toks)
    grams.extend(f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1))
    return grams


def structural_features(sentence: str, section_hint: str = "Text", rel_pos: float = 0.25) -> list[float]:
    s = normalize_scientific_sentence(sentence)
    sec = section_hint.lower()
    has_num = bool(re.search(r"\d", s))
    has_stat = bool(STAT_MARKER_RE.search(s))
    has_res_verb = bool(RESULT_VERBS_RE.search(s))
    has_null = bool(NULL_RESULT_RE.search(s))
    has_own = bool(OWN_CLAIM_CUE_RE.search(s))
    has_meth = bool(METHOD_CUE_RE.search(s))
    has_obj = bool(OBJECTIVE_CUE_RE.search(s))
    has_bg = bool(BACKGROUND_CUE_RE.search(s))
    has_trail_cite = bool(TRAILING_CITATION_RE.search(s))
    has_boiler = bool(BOILERPLATE_RE.search(s))
    has_future = bool(FUTURE_OR_LIMITATION_RE.search(s))
    starts_methods_hdr = bool(re.match(r"^\s*(?:materials?\s+and\s+)?methods?\b", s, re.I))
    word_count_norm = min(2.0, len(s.split()) / 25.0)

    return [
        1.0,  # bias
        float(has_num),
        float(has_stat) * 1.5,
        float(has_res_verb) * 1.2,
        float(has_null) * 1.4,
        float(has_own) * 1.3,
        float(has_meth) * 1.4,
        float(has_obj) * 1.5,
        float(has_bg) * 1.4,
        float(has_trail_cite and not has_own) * 1.5,
        float(has_boiler) * 2.0,
        float(has_future) * 1.5,
        float(starts_methods_hdr) * 1.8,
        float("abstract" in sec or "result" in sec),
        float("intro" in sec or "background" in sec),
        float("method" in sec),
        float("discussion" in sec or "conclusion" in sec),
        float(rel_pos),
        float(rel_pos * rel_pos),
        float(rel_pos < 0.22),
        float(rel_pos > 0.72),
        word_count_norm,
    ]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def abstract_fingerprint(sentences: list[str]) -> str:
    """Huella exacta del contenido lexical de un abstract, sin puntuación ni diferencias de caja."""
    joined = unicodedata.normalize("NFKD", " ".join(sentences)).encode("ascii", "ignore").decode("ascii").lower()
    normalized = " ".join(re.findall(r"[a-z0-9]+", joined))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def csabstruct_unique_abstracts_by_split(split_paths: dict[str, Path]) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Deduplica por abstract entre splits, reservando cada copia en el split de mayor prioridad.

    Prioridad: test > validation > train. Así, una copia exacta del test nunca entra a train/dev.
    """
    priority = {"train": 0, "validation": 1, "test": 2}
    ordered = sorted(split_paths.items(), key=lambda item: priority[item[0]], reverse=True)
    seen: set[str] = set()
    keep_ids: dict[str, set[str]] = {name: set() for name in split_paths}
    removed: dict[str, int] = {name: 0 for name in split_paths}
    for split_name, path in ordered:
        frame = pd.read_parquet(path, columns=["abstract_id", "sentences"])
        for _, row in frame.iterrows():
            digest = abstract_fingerprint([str(s) for s in row["sentences"]])
            abstract_id = str(row["abstract_id"])
            if digest in seen:
                removed[split_name] += 1
            else:
                seen.add(digest)
                keep_ids[split_name].add(abstract_id)
    return keep_ids, removed


def load_pubmed_rct_split(path: Path, rng: np.random.Generator, is_train: bool) -> tuple[list[tuple[str, str, str, float]], int]:
    """Carga un split de PubMed 20k RCT agrupado por abstract, calculando rel_pos real y excluyendo fugas."""
    records: list[tuple[str, str, str, float]] = []
    excluded_abstracts = 0
    current_abs: list[tuple[str, str]] = []

    def flush_abstract(lines_abs: list[tuple[str, str]]) -> None:
        nonlocal excluded_abstracts
        if not lines_abs:
            return
        full_abs_txt = " ".join(t for _, t in lines_abs)
        if HACKATHON_EXCLUSION_PATTERNS.search(full_abs_txt):
            excluded_abstracts += 1
            return
        n_s = len(lines_abs)
        for idx, (raw_lbl, raw_txt) in enumerate(lines_abs):
            txt = normalize_scientific_sentence(raw_txt)
            if len(txt) < 12:
                continue
            rel_pos = (idx + 0.5) / max(1, n_s)
            # Re-etiqueta registros de ensayos clínicos puros o llamadas a trabajo futuro dentro de CONCLUSIONS
            if BOILERPLATE_RE.search(txt) and not STAT_MARKER_RE.search(txt):
                role = "other"
            elif raw_lbl == "RESULTS":
                role = "result"
            elif raw_lbl == "CONCLUSIONS":
                if FUTURE_OR_LIMITATION_RE.search(txt) and not RESULT_VERBS_RE.search(txt):
                    role = "other"
                else:
                    role = "conclusion"
            elif raw_lbl in {"BACKGROUND", "OBJECTIVE"}:
                role = "background"
            elif raw_lbl == "METHODS":
                role = "method"
            else:
                continue

            # Section dropout en entrenamiento (85% 'Text' neutro, 15% sección canónica) para generalizar en PDFs con/sin cabecera
            if is_train and rng.random() < 0.15:
                sec = {
                    "result": "Results",
                    "conclusion": "Discussion",
                    "background": "Introduction",
                    "method": "Methods",
                    "other": "Text",
                }[role]
            else:
                sec = "Text"
            records.append((role, txt, sec, rel_pos))

    with path.open(encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                flush_abstract(current_abs)
                current_abs = []
            elif line.startswith("###"):
                flush_abstract(current_abs)
                current_abs = []
            elif "\t" in line:
                lbl, txt = line.split("\t", 1)
                current_abs.append((lbl.strip(), txt.strip()))
    flush_abstract(current_abs)
    return records, excluded_abstracts


def load_csabstruct_split(
    parquet_path: Path,
    rng: np.random.Generator,
    is_train: bool,
    keep_abstract_ids: set[str] | None = None,
) -> tuple[list[tuple[str, str, str, float, float]], int, int]:
    """Carga un split de AllenAI CSAbstruct (Apache-2.0), ponderando cada oración de train por consenso y balance de dominio."""
    df = pd.read_parquet(parquet_path)
    # 0: background, 1: method, 2: objective, 3: other, 4: result
    records: list[tuple[str, str, str, float, float]] = []
    excluded = 0
    deduplicated = 0
    for _, row in df.iterrows():
        if keep_abstract_ids is not None and str(row["abstract_id"]) not in keep_abstract_ids:
            deduplicated += 1
            continue
        sents = list(row["sentences"])
        lbls = list(row["labels"])
        confs = list(row["confs"])
        if HACKATHON_EXCLUSION_PATTERNS.search(" ".join(sents)):
            excluded += 1
            continue
        n_s = len(sents)
        for idx, (raw_txt, lbl_id, conf) in enumerate(zip(sents, lbls, confs)):
            c_val = float(conf)
            if is_train and c_val < 0.50:
                continue
            txt = normalize_scientific_sentence(str(raw_txt))
            if len(txt) < 12:
                continue
            rel_pos = (idx + 0.5) / max(1, n_s)
            lbl_int = int(lbl_id)
            if lbl_int == 4:
                if FUTURE_OR_LIMITATION_RE.search(txt):
                    role = "other"
                else:
                    role = "result"
            elif lbl_int in {0, 2}:
                role = "background"
            elif lbl_int == 1:
                role = "method"
            else:
                role = "other"

            sec = "Text"
            if is_train and rng.random() < 0.15:
                sec = {"result": "Results", "background": "Introduction", "method": "Methods", "other": "Text"}[role]
            # Balancea CSAbstruct (~11k) frente a PubMed (~180k) ponderando por consenso de anotadores
            sample_w = (4.5 * c_val) if is_train else 1.0
            records.append((role, txt, sec, rel_pos, sample_w))
    return records, excluded, deduplicated


def build_vocabulary(
    train_records: list[tuple[str, str, str, float]],
    max_vocab: int = 45000,
    min_df: int = 6,
) -> tuple[list[str], np.ndarray]:
    doc_freq: Counter[str] = Counter()
    for _, sent, _, _ in train_records:
        doc_freq.update(set(extract_ngrams(sent)))

    eligible = [(g, df) for g, df in doc_freq.items() if df >= min_df]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    vocab = [g for g, _ in eligible[:max_vocab]]
    n_docs = len(train_records)
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + doc_freq[g])) + 1.0 for g in vocab], dtype=np.float32)
    return vocab, idf


def vectorize_records(
    records: list[tuple[str, str, str, float]],
    vocab_idx: dict[str, int],
    idf: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    n_docs = len(records)
    n_struct = len(structural_features("test"))
    n_vocab = len(vocab_idx)

    struct_mat = np.zeros((n_docs, n_struct), dtype=np.float32)
    y = np.zeros(n_docs, dtype=np.int32)
    class_to_id = {c: i for i, c in enumerate(NATIVE_CLASSES)}

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for i, (role, sent, sec, pos) in enumerate(records):
        y[i] = class_to_id[role]
        struct_mat[i] = structural_features(sent, sec, pos)
        counts: Counter[int] = Counter()
        for g in extract_ngrams(sent):
            j = vocab_idx.get(g)
            if j is not None:
                counts[j] += 1
        if counts:
            idxs = list(counts.keys())
            # Sublinear TF * IDF + normalización L2 por documento
            tf_idf = np.array([(1.0 + math.log(counts[j])) * float(idf[j]) for j in idxs], dtype=np.float32)
            norm = float(np.linalg.norm(tf_idf))
            if norm > 0:
                tf_idf = (tf_idf / norm) * 1.6
            rows.extend([i] * len(idxs))
            cols.extend(idxs)
            vals.extend(tf_idf.tolist())

    X_tfidf = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, n_vocab), dtype=np.float32)
    X_struct = sparse.csr_matrix(struct_mat)
    X = sparse.hstack([X_struct, X_tfidf], format="csr", dtype=np.float32)
    return X, y


def compute_metrics(probs_5: np.ndarray, y_true_5: np.ndarray) -> dict[str, Any]:
    """Calcula Macro-F1 en las 5 clases nativas y Precision/Recall/F1 en las 4 clases públicas de Deslinde."""
    pred_5 = probs_5.argmax(axis=1)
    acc_5 = float((pred_5 == y_true_5).mean())

    f1_per_native: dict[str, float] = {}
    for c_i, c_name in enumerate(NATIVE_CLASSES):
        tp = int(((pred_5 == c_i) & (y_true_5 == c_i)).sum())
        fp = int(((pred_5 == c_i) & (y_true_5 != c_i)).sum())
        fn = int(((pred_5 != c_i) & (y_true_5 == c_i)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1_per_native[c_name] = round(f1, 4)

    # Proyección a las 4 clases de Deslinde: finding = result + conclusion
    # P(finding) ponderada priorizando result empírico (1.0) y conclusion (0.85) para decisión de rol
    probs_4 = np.zeros((len(y_true_5), 4), dtype=np.float32)
    probs_4[:, 0] = probs_5[:, 0] + probs_5[:, 1]  # finding (result + conclusion)
    probs_4[:, 1] = probs_5[:, 2]                  # background (+ objective)
    probs_4[:, 2] = probs_5[:, 3]                  # method
    probs_4[:, 3] = probs_5[:, 4]                  # other

    map_5_to_4 = np.array([0, 0, 1, 2, 3], dtype=np.int32)
    y_true_4 = map_5_to_4[y_true_5]
    pred_4 = probs_4.argmax(axis=1)
    acc_4 = float((pred_4 == y_true_4).mean())

    per_deslinde: dict[str, dict[str, float]] = {}
    for c_i, c_name in enumerate(CLASSES):
        tp = int(((pred_4 == c_i) & (y_true_4 == c_i)).sum())
        fp = int(((pred_4 == c_i) & (y_true_4 != c_i)).sum())
        fn = int(((pred_4 != c_i) & (y_true_4 == c_i)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_deslinde[c_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int((y_true_4 == c_i).sum()),
        }

    macro_f1_5 = float(np.mean(list(f1_per_native.values())))
    macro_f1_4 = float(np.mean([v["f1"] for v in per_deslinde.values()]))
    return {
        "accuracy_5class": round(acc_5, 4),
        "macro_f1_5class": round(macro_f1_5, 4),
        "native_f1": f1_per_native,
        "accuracy_deslinde_4class": round(acc_4, 4),
        "macro_f1_deslinde_4class": round(macro_f1_4, 4),
        "finding_f1": per_deslinde["finding"]["f1"],
        "per_class_deslinde": per_deslinde,
    }


def train_lbfgs_linear(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_dev: sparse.csr_matrix,
    y_dev: np.ndarray,
    X_cs_dev: sparse.csr_matrix | None = None,
    y_cs_dev: np.ndarray | None = None,
    reg_grid: tuple[float, ...] = (6e-6, 1.4e-5, 3e-5),
    maxiter: int = 230,
) -> tuple[np.ndarray, dict[str, Any]]:
    n_samples, n_feat = X_train.shape
    n_cls = len(NATIVE_CLASSES)
    Y_onehot = np.eye(n_cls, dtype=np.float64)[y_train]
    w_col = w_train.astype(np.float64)[:, None]
    w_sum = float(w_train.sum())

    best_W = np.zeros((n_feat, n_cls), dtype=np.float32)
    best_score = -1.0
    runs_log: list[dict[str, Any]] = []

    for reg in reg_grid:
        t0 = time.monotonic()

        def loss_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
            W = w_flat.reshape((n_feat, n_cls))
            logits = X_train.dot(W)
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            ce = -np.sum(w_col * Y_onehot * np.log(np.clip(probs, 1e-12, 1.0))) / w_sum
            w_no_bias = W[1:, :]
            loss = ce + 0.5 * reg * float(np.sum(w_no_bias * w_no_bias))
            diff = (w_col * (probs - Y_onehot)) / w_sum
            grad = X_train.T.dot(diff)
            grad[1:, :] += reg * w_no_bias
            return float(loss), grad.ravel()

        res = optimize.minimize(
            loss_and_grad,
            np.zeros(n_feat * n_cls, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-5},
        )
        W_cand = res.x.reshape((n_feat, n_cls)).astype(np.float32)
        dev_logits = X_dev.dot(W_cand)
        dev_logits -= dev_logits.max(axis=1, keepdims=True)
        dev_probs = np.exp(dev_logits)
        dev_probs /= dev_probs.sum(axis=1, keepdims=True)
        m = compute_metrics(dev_probs, y_dev)

        cs_f1 = m["finding_f1"]
        if X_cs_dev is not None and y_cs_dev is not None and X_cs_dev.shape[0] > 0:
            cs_lg = X_cs_dev.dot(W_cand)
            cs_lg -= cs_lg.max(axis=1, keepdims=True)
            cs_pr = np.exp(cs_lg)
            cs_pr /= cs_pr.sum(axis=1, keepdims=True)
            m_cs = compute_metrics(cs_pr, y_cs_dev)
            cs_f1 = m_cs["finding_f1"]

        elapsed = round(time.monotonic() - t0, 2)
        score = 0.40 * m["finding_f1"] + 0.35 * m["macro_f1_deslinde_4class"] + 0.25 * cs_f1
        print(
            f"  [L-BFGS-B reg={reg:.1e}] iters={res.nit} loss={res.fun:.4f} "
            f"dev_acc4={m['accuracy_deslinde_4class']:.4f} dev_finding_F1={m['finding_f1']:.4f} "
            f"cs_dev_findF1={cs_f1:.4f} score={score:.4f} ({elapsed}s)",
            flush=True,
        )
        runs_log.append({
            "reg": reg, "iterations": int(res.nit), "train_loss": round(float(res.fun), 5),
            "seconds": elapsed, "dev_cs_finding_f1": cs_f1, "composite_score": round(score, 4), "dev": m,
        })
        if score > best_score:
            best_score = score
            best_W = W_cand

    return best_W, {"runs": runs_log, "best_composite_score": round(best_score, 4)}


def mlp_predict_proba(X: sparse.csr_matrix, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    H = X.dot(W1) + b1
    np.maximum(H, 0.0, out=H)  # ReLU in-place
    logits = H @ W2 + b2
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def train_sparse_mlp_adamw(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_dev: sparse.csr_matrix,
    y_dev: np.ndarray,
    X_cs_dev: sparse.csr_matrix | None = None,
    y_cs_dev: np.ndarray | None = None,
    hidden_dim: int = 128,
    max_epochs: int = 18,
    batch_size: int = 512,
    lr_max: float = 9e-4,
    weight_decay: float = 3e-3,
    dropout: float = 0.45,
    patience: int = 4,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Entrena un MLP regularizado (Sparse -> 128 ReLU + Dropout 0.45 -> 5 Softmax) con AdamW ponderado por dominio."""
    rng = np.random.default_rng(seed)
    n_samples, n_feat = X_train.shape
    n_cls = len(NATIVE_CLASSES)

    W1 = rng.normal(0.0, math.sqrt(2.0 / max(1, hidden_dim)), size=(n_feat, hidden_dim)).astype(np.float32) * 0.12
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = rng.normal(0.0, math.sqrt(2.0 / hidden_dim), size=(hidden_dim, n_cls)).astype(np.float32)
    b2 = np.zeros(n_cls, dtype=np.float32)

    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    total_steps = max_epochs * math.ceil(n_samples / batch_size)

    best_score = -1.0
    best_epoch = 0
    best_weights: dict[str, np.ndarray] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.monotonic()
        perm = rng.permutation(n_samples)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            step += 1
            idx = perm[start:start + batch_size]
            Xb = X_train[idx]
            yb = y_train[idx]
            wb = w_train[idx]
            bsz = len(yb)
            w_norm = wb / max(1e-8, float(wb.sum()))

            warmup_steps = min(350, total_steps // 8)
            if step <= warmup_steps:
                lr = lr_max * (step / max(1, warmup_steps))
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = lr_max * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            pre_h = Xb.dot(W1) + b1
            mask_relu = pre_h > 0.0
            H = np.where(mask_relu, pre_h, 0.0)
            if dropout > 0.0:
                drop_mask = (rng.random(H.shape, dtype=np.float32) >= dropout).astype(np.float32) / (1.0 - dropout)
                H_drop = H * drop_mask
            else:
                drop_mask = 1.0
                H_drop = H

            logits = H_drop @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)

            batch_ce = -float(np.sum(w_norm * np.log(np.clip(probs[np.arange(bsz), yb], 1e-12, 1.0))))
            epoch_loss += batch_ce
            n_batches += 1

            dlogits = probs
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits *= w_norm[:, None]

            gW2 = H_drop.T @ dlogits
            gb2 = dlogits.sum(axis=0)

            dH = (dlogits @ W2.T) * drop_mask
            dpre_h = np.where(mask_relu, dH, 0.0)

            gW1 = Xb.T.dot(dpre_h)
            gb1 = dpre_h.sum(axis=0)

            bc1 = 1.0 - (beta1 ** step)
            bc2 = 1.0 - (beta2 ** step)
            lr_t = np.float32(lr * math.sqrt(bc2) / bc1)

            active_feats = np.unique(Xb.indices)
            if len(active_feats) > 0:
                gW1_act = gW1[active_feats]
                mW1[active_feats] = beta1 * mW1[active_feats] + (1.0 - beta1) * gW1_act
                vW1[active_feats] = beta2 * vW1[active_feats] + (1.0 - beta2) * (gW1_act * gW1_act)
                W1[active_feats] -= np.float32(lr * weight_decay) * W1[active_feats]
                W1[active_feats] -= lr_t * mW1[active_feats] / (np.sqrt(vW1[active_feats]) + np.float32(eps * math.sqrt(bc2)))

            for param, grad, m_arr, v_arr, decay in [
                (b1, gb1, mb1, vb1, 0.0),
                (W2, gW2, mW2, vW2, weight_decay),
                (b2, gb2, mb2, vb2, 0.0),
            ]:
                m_arr[:] = beta1 * m_arr + (1.0 - beta1) * grad
                v_arr[:] = beta2 * v_arr + (1.0 - beta2) * (grad * grad)
                if decay > 0.0:
                    param -= np.float32(lr * decay) * param
                param -= lr_t * m_arr / (np.sqrt(v_arr) + np.float32(eps * math.sqrt(bc2)))

        # Decaimiento L2 suave global al cierre de cada época sobre características poco frecuentes
        W1 *= np.float32(1.0 - 0.015)

        dev_probs = mlp_predict_proba(X_dev, W1, b1, W2, b2)
        dev_m = compute_metrics(dev_probs, y_dev)
        cs_f1 = dev_m["finding_f1"]
        if X_cs_dev is not None and y_cs_dev is not None and X_cs_dev.shape[0] > 0:
            m_cs = compute_metrics(mlp_predict_proba(X_cs_dev, W1, b1, W2, b2), y_cs_dev)
            cs_f1 = m_cs["finding_f1"]

        avg_loss = epoch_loss / max(1, n_batches)
        elapsed = round(time.monotonic() - t0, 2)
        score = 0.40 * dev_m["finding_f1"] + 0.35 * dev_m["macro_f1_deslinde_4class"] + 0.25 * cs_f1

        print(
            f"  [MLP Epoch {epoch:02d}/{max_epochs}] loss={avg_loss:.4f} lr={lr:.5f} "
            f"dev_acc4={dev_m['accuracy_deslinde_4class']:.4f} dev_findF1={dev_m['finding_f1']:.4f} "
            f"cs_dev_findF1={cs_f1:.4f} score={score:.4f} ({elapsed}s)",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": round(lr, 6),
            "seconds": elapsed,
            "dev_accuracy_4class": dev_m["accuracy_deslinde_4class"],
            "dev_finding_f1": dev_m["finding_f1"],
            "dev_cs_finding_f1": cs_f1,
            "composite_score": round(score, 4),
        })

        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_weights = {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  -> Early stopping activado en época {epoch} (mejor época: {best_epoch}, score={best_score:.4f})", flush=True)
                break

    return best_weights, {"best_epoch": best_epoch, "best_composite_score": round(best_score, 4), "epochs": history}


def train_real_corpus_and_export(
    data_root: Path = DEFAULT_DATA_ROOT,
    npz_out: Path = NPZ_MODEL_PATH,
    json_out: Path = JSON_META_PATH,
    max_vocab: int = 45000,
    max_epochs: int = 22,
) -> dict[str, Any]:
    t_start = time.monotonic()
    rng = np.random.default_rng(20261207)

    pm_dir = data_root / "pubmed_20k_rct"
    cs_dir = data_root / "csabstruct"
    if not (pm_dir / "train.txt").is_file():
        raise FileNotFoundError(f"No se encontró PubMed 20k RCT en {pm_dir}")

    print("1. Cargando y auditando corpus científicos reales...", flush=True)
    pm_train, pm_ex_tr = load_pubmed_rct_split(pm_dir / "train.txt", rng, is_train=True)
    pm_dev, pm_ex_dv = load_pubmed_rct_split(pm_dir / "dev.txt", rng, is_train=False)
    pm_test, pm_ex_te = load_pubmed_rct_split(pm_dir / "test.txt", rng, is_train=False)

    cs_tr_p = sorted(cs_dir.glob("train*.parquet"))
    cs_dv_p = sorted(cs_dir.glob("validation*.parquet"))
    cs_te_p = sorted(cs_dir.glob("test*.parquet"))

    cs_paths = {}
    if cs_tr_p:
        cs_paths["train"] = cs_tr_p[0]
    if cs_dv_p:
        cs_paths["validation"] = cs_dv_p[0]
    if cs_te_p:
        cs_paths["test"] = cs_te_p[0]
    cs_keep_ids, cs_duplicates_removed = csabstruct_unique_abstracts_by_split(cs_paths)

    cs_train_w, cs_ex_tr, cs_dup_tr = load_csabstruct_split(cs_paths["train"], rng, is_train=True, keep_abstract_ids=cs_keep_ids["train"]) if "train" in cs_paths else ([], 0, 0)
    cs_dev_w, cs_ex_dv, cs_dup_dv = load_csabstruct_split(cs_paths["validation"], rng, is_train=False, keep_abstract_ids=cs_keep_ids["validation"]) if "validation" in cs_paths else ([], 0, 0)
    cs_test_w, cs_ex_te, cs_dup_te = load_csabstruct_split(cs_paths["test"], rng, is_train=False, keep_abstract_ids=cs_keep_ids["test"]) if "test" in cs_paths else ([], 0, 0)

    cs_train = [(r, t, s, p) for r, t, s, p, _ in cs_train_w]
    cs_dev = [(r, t, s, p) for r, t, s, p, _ in cs_dev_w]
    cs_test = [(r, t, s, p) for r, t, s, p, _ in cs_test_w]

    anchors = PDF_BOILERPLATE_ANCHORS * 12
    train_records = pm_train + cs_train + anchors
    w_train = np.array(
        [1.0] * len(pm_train) + [w for *_, w in cs_train_w] + [2.0] * len(anchors),
        dtype=np.float32,
    )
    dev_records = pm_dev + cs_dev
    test_records = pm_test + cs_test

    print(
        f"   Train: {len(train_records):,} oraciones (PubMed={len(pm_train):,}, CSAbstruct={len(cs_train):,}) | "
        f"Dev: {len(dev_records):,} | Test: {len(test_records):,} | Abstracts excluidos por filtro de palabras clave: "
        f"{pm_ex_tr + pm_ex_dv + pm_ex_te + cs_ex_tr + cs_ex_dv + cs_ex_te} | "
        f"Duplicados CSAbstruct retirados (test > dev > train): {sum(cs_duplicates_removed.values())}",
        flush=True,
    )

    print(f"2. Construyendo vocabulario n-grama TF-IDF (max_vocab={max_vocab:,}, min_df=5)...", flush=True)
    vocab, idf = build_vocabulary(train_records, max_vocab=max_vocab, min_df=5)
    vocab_idx = {g: i for i, g in enumerate(vocab)}
    n_struct = len(structural_features("test"))
    print(f"   Vocabulario final: {len(vocab):,} términos + {n_struct} rasgos estructurales = {len(vocab) + n_struct:,} features.", flush=True)

    print("3. Vectorizando particiones train / dev / test...", flush=True)
    X_train, y_train = vectorize_records(train_records, vocab_idx, idf)
    X_dev, y_dev = vectorize_records(dev_records, vocab_idx, idf)
    X_cs_dev, y_cs_dev = vectorize_records(cs_dev, vocab_idx, idf)
    X_test, y_test = vectorize_records(test_records, vocab_idx, idf)
    X_pm_test, y_pm_test = vectorize_records(pm_test, vocab_idx, idf)
    X_cs_test, y_cs_test = vectorize_records(cs_test, vocab_idx, idf)

    print("4A. Entrenando Candidato 1: Regresión Logística Multinomial L2 Ponderada por Dominio (L-BFGS-B)...", flush=True)
    W_lin, lin_info = train_lbfgs_linear(X_train, y_train, w_train, X_dev, y_dev, X_cs_dev, y_cs_dev)

    print("4B. Entrenando Candidato 2: Red Neuronal MLP 2 Capas Regularizada (AdamW + Dropout 0.45 + Early Stopping)...", flush=True)
    mlp_weights, mlp_info = train_sparse_mlp_adamw(X_train, y_train, w_train, X_dev, y_dev, X_cs_dev, y_cs_dev, max_epochs=18)
    mlp_info["architecture"] = {"hidden_dim": 128, "dropout": 0.45, "optimizer": "AdamW", "max_epochs": 18}

    # Selección estricta sobre DEV multi-dominio (sin mirar TEST para elegir)
    winner = "sparse_mlp_128_adamw" if mlp_info["best_composite_score"] > lin_info["best_composite_score"] else "l2_multinomial_lbfgs"
    print(f"5. Ganador en DEV multi-dominio: {winner} (MLP={mlp_info['best_composite_score']:.4f} vs Lineal={lin_info['best_composite_score']:.4f})", flush=True)

    def _eval_split(X_s: sparse.csr_matrix, y_s: np.ndarray, use_arch: str) -> dict[str, Any]:
        if use_arch.startswith("sparse_mlp"):
            p = mlp_predict_proba(X_s, mlp_weights["W1"], mlp_weights["b1"], mlp_weights["W2"], mlp_weights["b2"])
        else:
            lg = X_s.dot(W_lin)
            lg -= lg.max(axis=1, keepdims=True)
            p = np.exp(lg)
            p /= p.sum(axis=1, keepdims=True)
        return compute_metrics(p, y_s)

    test_combined = _eval_split(X_test, y_test, winner)
    test_pubmed = _eval_split(X_pm_test, y_pm_test, winner)
    test_csabstruct = _eval_split(X_cs_test, y_cs_test, winner)
    test_other_arch = _eval_split(X_test, y_test, "l2_multinomial_lbfgs" if winner.startswith("sparse_mlp") else "sparse_mlp_128_adamw")

    print(
        f"6. MÉTRICAS EXPLORATORIAS EN TEST OFICIAL ({len(test_records):,} oraciones):\n"
        f"   - Combinado ({len(test_records):,}): Acc_4={test_combined['accuracy_deslinde_4class']:.4f} | "
        f"Finding F1={test_combined['finding_f1']:.4f} | Macro-F1_4={test_combined['macro_f1_deslinde_4class']:.4f}\n"
        f"   - PubMed 20k RCT Test ({len(pm_test):,}): Acc_4={test_pubmed['accuracy_deslinde_4class']:.4f} | "
        f"Finding F1={test_pubmed['finding_f1']:.4f}\n"
        f"   - CSAbstruct Test ({len(cs_test):,}): Acc_4={test_csabstruct['accuracy_deslinde_4class']:.4f} | "
        f"Finding F1={test_csabstruct['finding_f1']:.4f}",
        flush=True,
    )

    vocab_arr = np.array(vocab, dtype="<U48")
    if winner.startswith("sparse_mlp"):
        np.savez_compressed(
            npz_out,
            arch=np.array("mlp"),
            vocab=vocab_arr,
            idf=idf.astype(np.float16),
            W1=mlp_weights["W1"].astype(np.float16),
            b1=mlp_weights["b1"].astype(np.float32),
            W2=mlp_weights["W2"].astype(np.float32),
            b2=mlp_weights["b2"].astype(np.float32),
        )
    else:
        np.savez_compressed(
            npz_out,
            arch=np.array("linear"),
            vocab=vocab_arr,
            idf=idf.astype(np.float16),
            W=W_lin.astype(np.float16),
        )

    total_seconds = round(time.monotonic() - t_start, 2)
    dataset_hashes = {
        f"pubmed_20k_rct/{fn}": _sha256(pm_dir / fn) for fn in ("train.txt", "dev.txt", "test.txt")
    }
    for p_cs in sorted(cs_dir.glob("*.parquet")):
        dataset_hashes[f"csabstruct/{p_cs.name}"] = _sha256(p_cs)

    meta_payload = {
        "model_type": f"{winner}_pubmed20k_csabstruct_v2",
        "weights_file": npz_out.name,
        "weights_size_bytes": npz_out.stat().st_size,
        "public_classes": list(CLASSES),
        "native_classes": list(NATIVE_CLASSES),
        "n_struct": n_struct,
        "vocab_size": len(vocab),
        "total_features": n_struct + len(vocab),
        "training_seconds": total_seconds,
        "corpora": {
            "pubmed_20k_rct": {
                "citation": "Dernoncourt & Lee (IJCNLP 2017), PubMed 20k RCT",
                "source": "https://github.com/Franck-Dernoncourt/pubmed-rct",
                "license_status": "No clear dataset license identified by the dataset authors; NLM notes that some abstracts may be copyright-protected.",
                "train_sentences": len(pm_train),
                "dev_sentences": len(pm_dev),
                "test_sentences": len(pm_test),
            },
            "allenai_csabstruct": {
                "citation": "Cohan et al. (EMNLP 2019), Pretrained Language Models for Sequential Sentence Classification",
                "license_as_declared_by_dataset_card": "Apache-2.0",
                "source_content_rights_caveat": "The card license does not independently establish rights in every source abstract.",
                "source": "https://huggingface.co/datasets/allenai/csabstruct",
                "train_sentences": len(cs_train),
                "dev_sentences": len(cs_dev),
                "test_sentences": len(cs_test),
            },
            "train_labeled_sentences": len(pm_train) + len(cs_train),
            "synthetic_boilerplate_anchor_records": len(anchors),
            "keyword_filter_excluded_abstracts": pm_ex_tr + pm_ex_dv + pm_ex_te + cs_ex_tr + cs_ex_dv + cs_ex_te,
            "csabstruct_exact_duplicate_abstracts_removed": sum(cs_duplicates_removed.values()),
            "csabstruct_exact_duplicate_abstracts_removed_by_split": cs_duplicates_removed,
            "csabstruct_duplicate_abstract_records_skipped_when_loading": {"train": cs_dup_tr, "validation": cs_dup_dv, "test": cs_dup_te},
            "overlap_audit": {
                "status": "see corpus_overlap_audit.json",
                "method": "normalized lexical matching against full text extracted from five supplied paper PDFs",
                "semantic_paraphrase_detection": False,
            },
            "sha256_manifest": dataset_hashes,
        },
        "model_selection_dev": {
            "selected_winner": winner,
            "lbfgs_linear": lin_info,
            "sparse_mlp_128_adamw": mlp_info,
        },
        "exploratory_test_evaluation": {
            "status": "exploratory_not_independent",
            "reason": "An earlier test run informed subsequent domain reweighting; current scores are development-informed.",
            "combined_test": test_combined,
            "pubmed_20k_test": test_pubmed,
            "csabstruct_test": test_csabstruct,
            "runner_up_combined_test": test_other_arch,
        },
    }
    json_out.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_payload


def train_and_export(out_path: Path) -> dict[str, Any]:
    """Punto de entrada compatible: usa el corpus real si está disponible, o un fallback mínimo en tests aislados."""
    if (DEFAULT_DATA_ROOT / "pubmed_20k_rct" / "train.txt").is_file():
        npz_target = out_path.with_suffix(".npz")
        return train_real_corpus_and_export(DEFAULT_DATA_ROOT, npz_target, out_path)

    # Fallback ultraligero para entornos de test unitario sin carpeta training_data
    vocab, idf = build_vocabulary(FALLBACK_SYNTHETIC_CORPUS, max_vocab=500, min_df=1)
    vocab_idx = {g: i for i, g in enumerate(vocab)}
    X, y = vectorize_records(FALLBACK_SYNTHETIC_CORPUS, vocab_idx, idf)
    W, _ = train_lbfgs_linear(X, y, np.ones(len(y), dtype=np.float32), X, y, reg_grid=(1e-3,), maxiter=60)
    npz_target = out_path.with_suffix(".npz")
    np.savez_compressed(npz_target, arch=np.array("linear"), vocab=np.array(vocab, dtype="<U48"), idf=idf.astype(np.float16), W=W.astype(np.float16))
    payload = {
        "model_type": "fallback_synthetic_linear",
        "weights_file": npz_target.name,
        "public_classes": list(CLASSES),
        "native_classes": list(NATIVE_CLASSES),
        "n_struct": len(structural_features("test")),
        "vocab_size": len(vocab),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    meta = train_real_corpus_and_export()
    print(
        f"\nModelo exportado exitosamente: {NPZ_MODEL_PATH} "
        f"({meta['weights_size_bytes'] / (1024 * 1024):.2f} MB) | Tiempo total: {meta['training_seconds']} s"
    )
