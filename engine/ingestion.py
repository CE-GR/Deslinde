"""Ingesta multimodal 100% offline con EvidenceRegistry cerrado, reparación selectiva de OCR degradado,
extracción de tablas incrustadas en PDF, carga nativa de CSV/TSV/XLSX/XLS/RDA y ejecución aislada de
código en sandbox Bubblewrap (bwrap) sin red capturando stdout para contrastar resultados."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from itertools import islice
import os
import re
import selectors
import signal
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from engine.paths import OCR
from typing import Any

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
import pandas as pd
import pdfplumber
import rdata
import xlrd

SECTION_PATTERNS = [
    ("Abstract", re.compile(r"^\s*(?:a\s*b\s*s\s*t\s*r\s*a\s*c\s*t|summary|resumen)\b", re.I)),
    ("Introduction", re.compile(r"^\s*(?:1\.?\s+)?(?:introduction|background|introducci[oó]n)\b", re.I)),
    ("Methods", re.compile(r"^\s*(?:\d+\.?\s+)?(?:materials?\s+and\s+methods?|methods?|patients?\s+and\s+methods?|study\s+design|methodology|experimental\s+procedures?|statistical\s+analysis)\b", re.I)),
    ("Results", re.compile(r"^\s*(?:\d+\.?\s+)?(?:results?|findings?|resultados?)\b", re.I)),
    ("Discussion", re.compile(r"^\s*(?:\d+\.?\s+)?(?:discussion|conclusions?|discusi[oó]n|conclusiones?)\b", re.I)),
    ("References", re.compile(r"^\s*(?:references?|bibliography|literature\s+cited|referencias?)\b", re.I)),
]

SANDBOX_OUTPUT_LIMIT_BYTES = 1_048_576

CORRECTION_NAME_RE = re.compile(r"(correction|errat|retract|amendment|corrigendum)", re.I)

KNOWN_BIOMARKERS_RE = re.compile(
    r"\b(APOE|TP53|IDH1|IDH2|PTEN|EGFR|CDKN2A|CDK4|PIK3CA|PIK3R1|NF1|RB1|KRAS|BRAF|CTNNB1|"
    r"BRCA1|BRCA2|ERBB2|MYC|ALK|MET|RET|ROS1|NRGN|GAD1|AQP4|MBP|CSF1R|CD74|VCAN|FLT1|"
    r"TCF7L2|PPARG|KCNJ11|JAZF1|WFS1|HNF1B|SLC30A8|CDKAL1|IGF2BP2|CDKN2B|FTO|HHEX|NOTCH2|"
    r"ADAMTS9|THADA|TSPAN8|CDC123|TREM2|BIN1|CLU|PICALM|CR1|ABCA7|MS4A6A|SORL1|CEA|CA125|CA19-9)\b"
)
SNP_TOKEN_RE = re.compile(r"\brs\d{4,10}\b")
COHORT_PATTERNS = {
    "Framingham Heart / Offspring Study": re.compile(r"\bFramingham\s+(?:Offspring|Heart)\s+Study\b", re.I),
    "ROSMAP / Religious Orders Study": re.compile(r"\b(?:Religious\s+Orders\s+Study|ROSMAP|Memory\s+and\s+Aging\s+Project)\b", re.I),
    "ADNI": re.compile(r"\bAlzheimer['’]s\s+Disease\s+Neuroimaging\s+Initiative|\bADNI\b", re.I),
    "TCGA": re.compile(r"\bThe\s+Cancer\s+Genome\s+Atlas|\bTCGA\b", re.I),
    "UK Biobank": re.compile(r"\bUK\s+Biobank\b", re.I),
    "NHANES": re.compile(r"\bNHANES\b", re.I),
    "MIMIC": re.compile(r"\bMIMIC-(?:III|IV)\b", re.I),
    "Duke Bryan ADRC": re.compile(r"\bBryan\s+Alzheimer['’]s\s+Disease\s+Research\s+Center\b", re.I),
}
CONTROLLED_REPOS_RE = re.compile(
    r"\b(dbGaP|phs\d{6}|Synapse|syn\d{6,10}|EGA|EGAS\d+|controlled\s+access|upon\s+reasonable\s+request)\b",
    re.I,
)

# Patrones de corrupción típica en capas OCR antiguas incrustadas en PDFs científicos
OCR_CORRUPTION_PATTERNS = [
    re.compile(r"\b0\.\d+\s+t\s+0\.\d+\b"),           # '0.50 t 0.06' en vez de '0.50 ± 0.06'
    re.compile(r"(?:^|\s),[1B]A4\b"),                 # ',BA4' / ',1A4' en vez de 'βA4'
    re.compile(r"\b[a-z]+[A-Z][a-z]{2,}\b"),          # 'aUlele' (mayúscula espuria interna en minúsculas)
    re.compile(r"\b(?:alele|assocition|familil|highiy|Azheimer)\b"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_ws(text: str) -> str:
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", text)
    return " ".join(text.split())


def ocr_corruption_score(text: str) -> int:
    score = 0
    for pat in OCR_CORRUPTION_PATTERNS:
        hits = pat.findall(text)
        # Ignora CamelCase legítimo como CancerSEEK, Bioconductor, IndModel, McNemar
        if pat.pattern == r"\b[a-z]+[A-Z][a-z]{2,}\b":
            hits = [h for h in hits if not re.match(r"^(?:pH|mRNA|snRNA|scRNA|ctDNA|cfDNA|dbGaP|qPCR|eQTL)$", h)]
            if len(hits) >= 3:
                score += 2
        elif hits:
            score += len(hits)
    return score


@dataclass
class EvidenceRegistry:
    """Registro cerrado de coordenadas verificadas del expediente para garantizar 0 citas fabricadas."""
    paper_id: str
    valid_files: set[str] = field(default_factory=set)
    pdf_page_counts: dict[str, int] = field(default_factory=dict)
    line_counts: dict[str, int] = field(default_factory=dict)
    sheet_names: dict[str, set[str]] = field(default_factory=dict)
    rda_objects: dict[str, set[str]] = field(default_factory=dict)
    anchors: dict[str, str] = field(default_factory=dict)

    def register_citation(self, rel_file: str, locator: str, excerpt: str = "") -> str:
        loc = locator.strip()
        sep = "" if loc.startswith((":", "#")) else " "
        cite = f"[{self.paper_id} | {rel_file}{sep}{loc}]".replace("  ", " ").strip()
        if excerpt:
            self.anchors[cite] = excerpt[:280]
        else:
            self.anchors.setdefault(cite, loc)
        return cite

    def validate_citation(self, citation: str) -> bool:
        """Comprueba que la cita apunte a un archivo y rango/página/hoja/objeto realmente existente."""
        m = re.fullmatch(r"\[\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]", citation.strip())
        if not m:
            return False
        pid, rest = m.group(1).strip(), m.group(2).strip()
        if pid != self.paper_id:
            return False
        matched_file = next(
            (
                vf for vf in sorted(self.valid_files | self.pdf_page_counts.keys() | self.line_counts.keys() | self.sheet_names.keys() | self.rda_objects.keys(), key=len, reverse=True)
                if rest == vf or rest.startswith((vf + " ", vf + ":", vf + "#"))
            ),
            None,
        )
        if not matched_file:
            return False
        tail = rest[len(matched_file):].strip()
        if matched_file in self.pdf_page_counts:
            max_p = self.pdf_page_counts[matched_file]
            pages = [int(x) for x in re.findall(r"\bp\.?\s*(\d+)\b", tail)]
            if not pages or any(p < 1 or p > max_p for p in pages):
                return False
        if matched_file in self.line_counts and ":L" in tail:
            max_l = self.line_counts[matched_file]
            lines = [int(x) for x in re.findall(r"L(\d+)", tail)]
            if not lines or any(ln < 1 or ln > max_l for ln in lines):
                return False
        if matched_file in self.sheet_names and "#" in tail:
            sheet_part = tail.split("#", 1)[1].split("!", 1)[0].split("(", 1)[0].strip()
            if sheet_part and sheet_part not in self.sheet_names[matched_file]:
                return False
        if matched_file in self.rda_objects and "#" in tail:
            obj_part = tail.split("#", 1)[1].split(" ", 1)[0].split("(", 1)[0].strip()
            if obj_part and obj_part not in self.rda_objects[matched_file]:
                return False
        return True


@dataclass
class PageRecord:
    page: int
    text: str
    raw_text: str
    lines: list[str]
    ocr_used: bool = False
    ocr_corruption_detected: int = 0
    sections_found: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)


@dataclass
class PdfArtifact:
    rel_path: str
    sha256: str
    is_correction: bool
    is_supplement: bool
    pages: list[PageRecord]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


@dataclass
class TableArtifact:
    rel_path: str
    source_kind: str  # csv, xlsx, xls, rda, pdf_table
    sheet_or_object: str
    header_line: int
    df: pd.DataFrame
    title_note: str = ""
    excel_range: str = ""
    formula_findings: list[str] = field(default_factory=list)
    column_groups: dict[str, str] = field(default_factory=dict)
    truncated: bool = False

    @property
    def citation_target(self) -> str:
        if self.sheet_or_object:
            return f"{self.rel_path}#{self.sheet_or_object}"
        return self.rel_path

    @property
    def locator_string(self) -> str:
        if self.source_kind in {"xlsx", "xls"} and self.sheet_or_object:
            if self.excel_range:
                return f"#{self.sheet_or_object}!{self.excel_range}"
            return f"#{self.sheet_or_object}!R{self.header_line}-R{self.header_line + len(self.df)}"
        if self.source_kind == "rda" and self.sheet_or_object:
            return f"#{self.sheet_or_object} ({len(self.df)} rows)"
        if self.source_kind == "pdf_table":
            return self.sheet_or_object  # e.g., "p.3 Table 1"
        return f":L1-L{self.header_line + len(self.df)}"


@dataclass
class CodeArtifact:
    rel_path: str
    language: str
    line_count: int
    content: str
    static_findings: list[tuple[str, str]] = field(default_factory=list)
    execution_result: dict[str, Any] | None = None


@dataclass
class PaperBundle:
    paper_id: str
    folder: Path
    title: str
    doi: str
    readme_text: str
    file_hashes: dict[str, str]
    manifest_checks: list[dict[str, Any]]
    main_pdf: PdfArtifact | None
    supplement_pdfs: list[PdfArtifact]
    tables: list[TableArtifact]
    code_files: list[CodeArtifact]
    doc_files: dict[str, str]
    registry: EvidenceRegistry
    detected_genes: set[str] = field(default_factory=set)
    detected_snps: set[str] = field(default_factory=set)
    detected_cohorts: set[str] = field(default_factory=set)
    controlled_access_notes: list[tuple[str, str]] = field(default_factory=list)


def ocr_pdf_page(pdf_path: Path, page_num: int, dpi: int = 220, *, scanned: bool = False,
                 block_reading: bool = False, single_column: bool = False) -> str:
    """Respaldo OCR local (pdftoppm + tesseract con eng instalado) para páginas sin texto o con OCR corrupto."""
    if not (shutil.which("pdftoppm") and shutil.which("tesseract")):
        return ""
    try:
        langs = subprocess.check_output(["tesseract", "--list-langs"], stderr=subprocess.STDOUT, timeout=5).decode("utf-8", "replace")
        args = []
        if not re.search(r"^\s*eng\s*$", langs, re.M):
            local = OCR
            if not scanned or not (local / "eng.traineddata").is_file():
                return ""
            args = ["--tessdata-dir", str(local)]
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "page"
            render = ["-scale-to", "2350", "-gray"] if block_reading or single_column else ["-r", str(dpi)]
            segmentation = ["--psm", "4"] if single_column else ["--psm", "6"] if block_reading else []
            subprocess.run(
                ["pdftoppm", "-f", str(page_num), "-l", str(page_num), *render, "-png", str(pdf_path), str(prefix)],
                check=True,
                capture_output=True,
                timeout=30,
            )
            imgs = sorted(Path(tmp).glob("page*.png"))
            if not imgs:
                return ""
            out = subprocess.check_output(
                ["tesseract", str(imgs[0]), "stdout", *args, "-l", "eng", *segmentation],
                stderr=subprocess.DEVNULL,
                timeout=45,
            )
            return out.decode("utf-8", errors="replace")
    except Exception:
        return ""


def read_pdf_artifact(
    pdf_path: Path,
    rel_path: str,
    registry: EvidenceRegistry,
    is_supplement: bool = False,
) -> tuple[PdfArtifact, list[TableArtifact]]:
    digest = sha256_file(pdf_path)
    raw = subprocess.check_output(
        ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
        stderr=subprocess.DEVNULL,
        timeout=90,
    ).decode("utf-8", "replace")
    raw_pages = raw.removesuffix("\f").split("\f")

    extracted_tables_by_page: dict[int, list[list[list[str]]]] = {}
    pdf_table_artifacts: list[TableArtifact] = []

    if pdf_path.stat().st_size <= 4_000_000:
        try:
            max_table_pages = min(len(raw_pages), 12)
            with pdfplumber.open(str(pdf_path)) as pdf:
                for idx in range(max_table_pages):
                    from engine.verification.reclassification import reclassification_pdf_table
                    reclassification = reclassification_pdf_table(pdf.pages[idx]) if re.search(r'Table\s+\d+\.\s+Reclassification', raw_pages[idx], re.I) else None
                    if reclassification is not None:
                        title, columns, rows = reclassification
                        loc = f"p.{idx+1} {title.split('.')[0]} (reclassification records)"
                        registry.register_citation(rel_path, loc, title)
                        pdf_table_artifacts.append(TableArtifact(rel_path, "pdf_table", loc, 1, pd.DataFrame(rows, columns=columns), title_note=title))
                    from engine.verification.pathways import pathway_pdf_table
                    pathway = pathway_pdf_table(pdf.pages[idx]) if re.search(r'Table\s+\d+\.\s+[^\n]*pathways', raw_pages[idx], re.I) else None
                    if pathway is not None:
                        title, columns, rows, groups = pathway
                        loc = f"p.{idx+1} {title.split('.')[0]} (pathway records)"
                        registry.register_citation(rel_path, loc, title)
                        pdf_table_artifacts.append(TableArtifact(rel_path, "pdf_table", loc, 1, pd.DataFrame(rows, columns=columns), title_note=title, column_groups=groups))
                    from engine.verification.clinical_tables import clinical_pdf_table
                    clinical = clinical_pdf_table(pdf.pages[idx]) if re.search(r"Table\s+\d+\.\s+[^\n]*patients", raw_pages[idx], re.I) else None
                    if clinical is not None:
                        title, columns, rows = clinical
                        loc = f"p.{idx+1} {title.split('.')[0]} (patient records)"
                        registry.register_citation(rel_path, loc, title)
                        pdf_table_artifacts.append(TableArtifact(rel_path, "pdf_table", loc, 1, pd.DataFrame(rows, columns=columns), title_note=title))
                    tbls = pdf.pages[idx].extract_tables() or []
                    cleaned_tbls = []
                    for t_i, tb in enumerate(tbls, 1):
                        rows = [[clean_ws(c or "") for c in r] for r in tb if r and any((c or "").strip() for c in r)]
                        if len(rows) >= 3 and len(rows[0]) >= 2:
                            cleaned_tbls.append(rows)
                            hdr_idx, note = detect_header_row(rows)
                            cols = make_unique_columns(rows[hdr_idx])
                            body = [
                                r[:len(cols)] + [""] * max(0, len(cols) - len(r))
                                for r in rows[hdr_idx + 1:]
                                if any(str(v).strip() for v in r)
                            ]
                            if len(body) >= 2:
                                df_pdf = pd.DataFrame(body, columns=cols)
                                loc = f"p.{idx + 1} (embedded table {t_i})"
                                registry.register_citation(rel_path, loc, ", ".join(cols[:6]))
                                pdf_table_artifacts.append(TableArtifact(
                                    rel_path=rel_path,
                                    source_kind="pdf_table",
                                    sheet_or_object=loc,
                                    header_line=1,
                                    df=df_pdf,
                                    title_note=note,
                                ))
                    if cleaned_tbls:
                        extracted_tables_by_page[idx + 1] = cleaned_tbls
        except Exception:
            pass

    pages: list[PageRecord] = []
    registry.valid_files.add(rel_path)
    registry.pdf_page_counts[rel_path] = len(raw_pages)

    current_sec = "Abstract/Intro"
    image_document = sum(len(p.strip()) < 40 for p in raw_pages) > len(raw_pages) / 2
    for i, raw_pg_txt in enumerate(raw_pages, 1):
        pg_txt = raw_pg_txt
        ocr_used = False
        corr_score = ocr_corruption_score(raw_pg_txt)
        # Re-ejecuta OCR si la página está vacía (< 40 chars) O si tiene corrupción severa en las primeras páginas
        sparse = len(raw_pg_txt.strip()) < (180 if image_document else 40)
        if sparse or (corr_score >= 3 and i <= 4):
            ocr_txt = ocr_pdf_page(pdf_path, i, scanned=sparse)
            if len(ocr_txt.strip()) >= max(40, int(len(raw_pg_txt.strip()) * 0.55)):
                if (sparse and len(ocr_txt.strip()) > len(raw_pg_txt.strip())) or ocr_corruption_score(ocr_txt) < corr_score:
                    pg_txt = ocr_txt
                    ocr_used = True

        # Deshace guiones de corte de línea
        pg_txt_clean = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", pg_txt)
        lines = [ln.strip() for ln in pg_txt_clean.splitlines() if ln.strip()]
        secs = []
        for ln in lines[:55]:
            # Solo detecta cabeceras reales de sección (líneas cortas sin punto final de prosa)
            if len(ln) <= 45 and not ln.endswith((".", ",", ";")) and not re.search(r"\b(?:extended\s+data|online\s+methods|see\s+['‘])", ln, re.I):
                for sec_name, pat in SECTION_PATTERNS:
                    if pat.match(ln) and sec_name not in secs:
                        secs.append(sec_name)
                        current_sec = sec_name
        if not secs:
            secs = [current_sec]

        pages.append(PageRecord(
            page=i,
            text=pg_txt_clean,
            raw_text=raw_pg_txt,
            lines=lines,
            ocr_used=ocr_used,
            ocr_corruption_detected=corr_score,
            sections_found=secs,
            tables=extracted_tables_by_page.get(i, []),
        ))
        registry.register_citation(rel_path, f"p.{i}", clean_ws(pg_txt_clean[:220]))

    is_corr = bool(CORRECTION_NAME_RE.search(pdf_path.name)) or bool(
        pages and re.search(
            r"\b(Author\s+Correction|CORRECTIONS?\s*&\s*AMENDMENTS|Erratum|Corrigendum|Retraction)\b",
            pages[0].text[:700],
            re.I,
        )
    )
    return PdfArtifact(
        rel_path=rel_path,
        sha256=digest,
        is_correction=is_corr,
        is_supplement=is_supplement,
        pages=pages,
    ), pdf_table_artifacts


def detect_header_row(rows: list[list[Any]]) -> tuple[int, str]:
    title_parts = []
    best_idx = 0
    best_score = -1
    for idx in range(min(len(rows), 10)):
        row = rows[idx]
        non_empty = [str(v).strip() for v in row if v is not None and str(v).strip() != ""]
        if not non_empty:
            continue
        if len(non_empty) == 1 and idx < 3:
            title_parts.append(non_empty[0])
            continue
        str_cells = sum(1 for v in non_empty if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?", v, re.I))
        score = len(non_empty) * 2 + str_cells
        if score > best_score:
            best_score = score
            best_idx = idx
            if idx + 1 < len(rows):
                nxt = [v for v in rows[idx + 1] if v is not None and str(v).strip() != ""]
                if len(nxt) >= max(2, len(non_empty) // 2) and any(
                    isinstance(v, (int, float)) or re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", str(v).strip())
                    for v in nxt
                ):
                    break
    return best_idx, " ".join(title_parts)


def make_unique_columns(raw_cols: list[Any]) -> list[str]:
    seen: dict[str, int] = {}
    cols = []
    for idx, c in enumerate(raw_cols):
        name = clean_ws(str(c)) if c is not None and str(c).strip() != "" else f"col_{idx + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}__{seen[name]}"
        else:
            seen[name] = 1
        cols.append(name)
    return cols


def column_group_labels(rows, header_index, columns):
    """Retain spanning labels above a tabular header without replacing it."""
    groups = {}
    for row in rows[:header_index]:
        starts = [(i, clean_ws(str(v))) for i, v in enumerate(row)
                  if v is not None and str(v).strip()]
        if not starts:
            continue
        for j, (start, label) in enumerate(starts):
            end = starts[j + 1][0] if j + 1 < len(starts) else len(columns)
            for i in range(start, min(end, len(columns))):
                groups[columns[i]] = label
    return groups


def load_csv_artifact(path: Path, rel_path: str, registry: EvidenceRegistry) -> list[TableArtifact]:
    raw_lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    registry.valid_files.add(rel_path)
    registry.line_counts[rel_path] = max(1, len(raw_lines))
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    if path.suffix.lower() != ".tsv" and raw_lines:
        candidates = []
        for sep in (",", ";", "\t", "|"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(islice((r for r in csv.reader(stream, delimiter=sep) if r), 30))
            if rows and len(rows[0]) > 1 and all(len(r) == len(rows[0]) for r in rows):
                candidates.append(sep)
        if len(candidates) > 1:
            raise ValueError("Separador CSV ambiguo")
        if candidates:
            delim = candidates[0]
    df = pd.read_csv(path, sep=delim)
    registry.register_citation(rel_path, f":L1-L{max(1, len(raw_lines))}", ", ".join(map(str, df.columns[:8])))
    return [TableArtifact(rel_path=rel_path, source_kind="csv", sheet_or_object="", header_line=1, df=df)]


def _scan_xlsx_formulas(path: Path) -> dict[str, list[str]]:
    """Audita errores de fórmula (#REF!, #DIV/0!) y rangos =SUM(...) truncados en libros Excel <= 3 MB."""
    findings_by_sheet: dict[str, list[str]] = {}
    if path.stat().st_size > 3_000_000:
        return findings_by_sheet
    wb_f = openpyxl.load_workbook(path, read_only=True, data_only=False)
    try:
        for sheet in wb_f.sheetnames:
            ws = wb_f[sheet]
            rows_f: list[list[Any]] = []
            for r_i, row in enumerate(ws.iter_rows(values_only=True)):
                rows_f.append(list(row))
                if r_i >= 2500:
                    break
            sheet_errs: list[str] = []
            for r_idx, row in enumerate(rows_f, 1):
                for c_idx, val in enumerate(row, 1):
                    if not isinstance(val, str):
                        continue
                    s_val = val.strip()
                    if s_val in {"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#NUM!"}:
                        sheet_errs.append(f"Error de fórmula Excel `{s_val}` en celda `{get_column_letter(c_idx)}{r_idx}`.")
                    elif s_val.startswith("="):
                        m_sum = re.fullmatch(r"=\s*SUM\(([A-Z]+)(\d+):([A-Z]+)(\d+)\)", s_val, re.I)
                        if m_sum and m_sum.group(1).upper() == m_sum.group(3).upper():
                            col_let = m_sum.group(1).upper()
                            end_r = int(m_sum.group(4))
                            # Si la fila siguiente inmediata (end_r + 1) antes del total tiene un valor numérico sin sumar, alerta rango truncado
                            if end_r + 1 < r_idx and end_r < len(rows_f):
                                nxt_val = rows_f[end_r][c_idx - 1] if c_idx - 1 < len(rows_f[end_r]) else None
                                if isinstance(nxt_val, (int, float)) and nxt_val != 0:
                                    sheet_errs.append(
                                        f"Rango `=SUM({col_let}{m_sum.group(2)}:{col_let}{end_r})` en `{get_column_letter(c_idx)}{r_idx}` excluye la fila numérica contigua `{col_let}{end_r + 1}` ({nxt_val})."
                                    )
            if sheet_errs:
                findings_by_sheet[sheet] = sheet_errs[:8]
    except Exception:
        pass
    finally:
        wb_f.close()
    return findings_by_sheet


def load_xlsx_artifacts(path: Path, rel_path: str, registry: EvidenceRegistry) -> list[TableArtifact]:
    artifacts: list[TableArtifact] = []
    registry.valid_files.add(rel_path)
    registry.sheet_names[rel_path] = set()
    formula_map = _scan_xlsx_formulas(path)
    row_cap = 25000
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in wb.sheetnames:
            registry.sheet_names[rel_path].add(sheet)
            ws = wb[sheet]
            rows = []
            for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                rows.append(list(row))
                if r_idx >= row_cap:
                    break
            if not rows:
                continue
            hdr_idx, title_note = detect_header_row(rows)
            width = max((i for r in rows[hdr_idx:] for i, value in enumerate(r, 1)
                         if value is not None and str(value).strip()), default=0)
            if not width:
                continue
            cols = make_unique_columns(rows[hdr_idx][:width])
            data_rows = []
            last_excel_row = hdr_idx + 1
            for offset, r in enumerate(rows[hdr_idx + 1:], start=hdr_idx + 2):
                if any(v is not None and str(v).strip() != "" for v in r):
                    data_rows.append(r[:len(cols)] + [None] * max(0, len(cols) - len(r)))
                    last_excel_row = offset
            df = pd.DataFrame(data_rows, columns=cols)
            col_let = get_column_letter(max(1, len(cols)))
            xl_range = f"A{hdr_idx + 1}:{col_let}{max(hdr_idx + 1, last_excel_row)}"
            registry.register_citation(rel_path, f"#{sheet}!{xl_range}", title_note or ", ".join(cols[:8]))
            artifacts.append(TableArtifact(
                rel_path=rel_path,
                source_kind="xlsx",
                sheet_or_object=sheet,
                header_line=hdr_idx + 1,
                df=df,
                title_note=title_note,
                excel_range=xl_range,
                formula_findings=formula_map.get(sheet, []),
                column_groups=column_group_labels(rows, hdr_idx, cols),
                truncated=len(rows) > row_cap,
            ))
    finally:
        wb.close()
    return artifacts


def load_xls_artifacts(path: Path, rel_path: str, registry: EvidenceRegistry) -> list[TableArtifact]:
    artifacts: list[TableArtifact] = []
    registry.valid_files.add(rel_path)
    registry.sheet_names[rel_path] = set()
    bk = xlrd.open_workbook(str(path))
    for sheet in bk.sheet_names():
        registry.sheet_names[rel_path].add(sheet)
        sh = bk.sheet_by_name(sheet)
        rows = [[sh.cell_value(r, c) for c in range(sh.ncols)] for r in range(min(sh.nrows, 25000))]
        if not rows:
            continue
        hdr_idx, title_note = detect_header_row(rows)
        cols = make_unique_columns(rows[hdr_idx])
        data_rows = [r for r in rows[hdr_idx + 1:] if any(v is not None and str(v).strip() != "" for v in r)]
        df = pd.DataFrame(data_rows, columns=cols)
        col_let = get_column_letter(max(1, len(cols)))
        xl_range = f"A{hdr_idx + 1}:{col_let}{hdr_idx + 1 + len(data_rows)}"
        registry.register_citation(rel_path, f"#{sheet}!{xl_range}", title_note or ", ".join(cols[:8]))
        artifacts.append(TableArtifact(
            rel_path=rel_path,
            source_kind="xls",
            sheet_or_object=sheet,
            header_line=hdr_idx + 1,
            df=df,
            title_note=title_note,
            excel_range=xl_range,
        ))
    return artifacts


def load_rda_artifacts(path: Path, rel_path: str, registry: EvidenceRegistry) -> list[TableArtifact]:
    artifacts: list[TableArtifact] = []
    registry.valid_files.add(rel_path)
    registry.rda_objects[rel_path] = set()
    parsed = rdata.read_rda(path) if path.suffix.lower() in {".rda", ".rdata"} else {"rds_object": rdata.read_rds(path)}
    for obj_name, obj_val in parsed.items():
        registry.rda_objects[rel_path].add(obj_name)
        if isinstance(obj_val, pd.DataFrame):
            df = obj_val.copy()
        else:
            try:
                df = pd.DataFrame(obj_val)
            except Exception:
                continue
        registry.register_citation(rel_path, f"#{obj_name} ({len(df)} rows)", ", ".join(map(str, df.columns[:8])))
        artifacts.append(TableArtifact(
            rel_path=rel_path,
            source_kind="rda",
            sheet_or_object=obj_name,
            header_line=1,
            df=df,
        ))
    return artifacts


def run_python_sandboxed(script_path: Path, rel_path: str, study_folder: Path, timeout_s: int = 20) -> dict[str, Any]:
    """Ejecuta un script Python del estudio en Bubblewrap (bwrap) con red deshabilitada y carpeta en solo lectura,
    capturando stdout/stderr para verificar si reproduce las cifras publicadas. Si bwrap no está disponible o falla,
    el código no se ejecuta sin aislamiento."""
    py_exe = os.sys.executable if Path(os.sys.executable).exists() else "/usr/bin/python3"
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return {
            "ran": False,
            "sandbox": "not_run",
            "reason": "Bubblewrap (bwrap) no está disponible; el script quedó auditado estáticamente y no se ejecutó.",
        }
    if not Path("/usr").exists():
        return {"ran": False, "sandbox": "not_run", "reason": "No se encontró /usr para construir el entorno aislado."}

    try:
        with tempfile.TemporaryDirectory() as work:
            cmd = [
                bwrap,
                "--die-with-parent",
                "--unshare-all",
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib", "/lib64",
                "--proc", "/proc",
                "--dev", "/dev",
                "--tmpfs", "/tmp",
                "--ro-bind", str(study_folder.resolve()), "/study",
                "--chdir", "/study",
            ]
            # Monta el virtualenv en una ruta estable para soportar espacios en los directorios del host.
            venv_root = Path(py_exe).absolute().parents[1]
            sandbox_py = py_exe
            if str(venv_root) != "/usr" and venv_root.exists():
                cmd.extend(["--ro-bind", str(venv_root), "/venv"])
                sandbox_py = f"/venv/bin/{Path(py_exe).name}"
            cmd.extend(["--", sandbox_py, "-I", "-B", f"/study/{rel_path}"])
            proc = subprocess.Popen(
                cmd,
                cwd=work,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            assert proc.stdout is not None and proc.stderr is not None
            selector = selectors.DefaultSelector()
            selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
            selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
            captured = {"stdout": bytearray(), "stderr": bytearray()}
            total_bytes = 0
            output_limited = False
            timed_out = False
            deadline = time.monotonic() + timeout_s
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0 and proc.poll() is None:
                    timed_out = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                events = selector.select(timeout=min(0.1, max(0.0, remaining)))
                for key, _ in events:
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    if output_limited:
                        continue
                    total_bytes += len(chunk)
                    stream = key.data
                    available = max(0, SANDBOX_OUTPUT_LIMIT_BYTES - len(captured[stream]))
                    if available:
                        captured[stream].extend(chunk[:available])
                    if total_bytes > SANDBOX_OUTPUT_LIMIT_BYTES:
                        output_limited = True
                        if proc.poll() is None:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
            proc.wait(timeout=1)
            stdout = captured["stdout"].decode("utf-8", "replace").strip()
            stderr = captured["stderr"].decode("utf-8", "replace").strip()
            if timed_out:
                return {"ran": False, "sandbox": "bwrap", "reason": f"Tiempo límite excedido ({timeout_s} s); grupo de procesos terminado."}
            if proc.returncode != 0 and stderr.lstrip().startswith("bwrap:"):
                return {
                    "ran": False,
                    "sandbox": "bwrap",
                    "returncode": proc.returncode,
                    "reason": f"Bubblewrap no pudo iniciar el entorno; el script no se ejecutó: {stderr[:500]}",
                }
            return {
                "ran": True,
                "sandbox": "bwrap (network-isolated, read-only bind)",
                "returncode": proc.returncode,
                "stdout": stdout[:2000],
                "stderr": stderr[:1000],
                "output_limited": output_limited,
                "output_limit_bytes": SANDBOX_OUTPUT_LIMIT_BYTES,
            }
    except subprocess.TimeoutExpired:
        return {"ran": False, "sandbox": "bwrap", "reason": f"Tiempo límite excedido ({timeout_s} s)."}
    except Exception as exc:
        return {
            "ran": False,
            "sandbox": "bwrap",
            "reason": f"Falló el aislamiento; el script no se ejecutó fuera del sandbox: {exc}",
        }


def _scan_static_code_lines(
    code_lines: list[str],
    loc_fn,
    is_python: bool = True,
) -> list[tuple[str, str]]:
    """Auditoría estática común para .py, .R y celdas de código en .ipynb."""
    findings: list[tuple[str, str]] = []
    fit_loc = None
    split_loc = None
    for idx, ln in enumerate(code_lines, 1):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        loc = loc_fn(idx, ln)
        if re.search(r"\b(?:fit_transform|(?:StandardScaler|MinMaxScaler|PCA|SimpleImputer)\([^)]*\)\.fit)\b", ln):
            fit_loc = fit_loc or (idx, loc)
        if re.search(r"\b(?:train_test_split|KFold|StratifiedKFold)\b", ln):
            split_loc = (idx, loc)
        if re.search(r"\b(?:p_val|pval|p_value)\s*<\s*0\.05\b.*\b(?:continue|append|keep)\b", ln):
            findings.append((loc, "Posible selección post-hoc por umbral p < 0.05 sin corrección por pruebas múltiples."))
        if re.search(r"^\s*(?:reported_)?(?:accuracy|auc|f1|sensitivity|specificity|p_value)\s*=\s*(?:0\.\d{2,4}|\d{2}\.\d+)\s*(?:#|$)", ln, re.I):
            findings.append((loc, "Métrica clave asignada como constante literal (hardcoded) en lugar de calcularse sobre los datos."))
        if re.search(r"\b(?:dropna|filter)\b.*\b(?:test|eval)\b", ln, re.I) and "pred" in ln.lower():
            findings.append((loc, "Filtrado selectivo de observaciones en evaluación; verificar si altera el denominador reportado."))
        if re.search(r"\balternative\s*=\s*[\"'](?:greater|less)[\"']", ln, re.I):
            findings.append((loc, "Prueba de hipótesis unilateral (`alternative='greater'/'less'`) en el código; verificar si el texto declara prueba bilateral (two-sided)."))

    if fit_loc and split_loc and fit_loc[0] < split_loc[0]:
        findings.append((
            fit_loc[1],
            "Posible fuga de datos (data leakage): transformación ajustada sobre todo el dataset antes de separar entrenamiento y prueba.",
        ))

    if is_python:
        try:
            ast.parse("\n".join(code_lines))
        except SyntaxError as exc:
            err_idx = min(max(1, exc.lineno or 1), max(1, len(code_lines)))
            findings.append((loc_fn(err_idx, ""), f"Error de sintaxis en código Python: {exc.msg}."))
    return findings


def audit_code_file(path: Path, rel_path: str, folder: Path, registry: EvidenceRegistry) -> CodeArtifact:
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = content.splitlines()
    max_raw_lines = max(1, len(lines))
    registry.valid_files.add(rel_path)
    registry.line_counts[rel_path] = max_raw_lines
    registry.register_citation(rel_path, f":L1-L{max_raw_lines}", lines[0] if lines else rel_path)

    ext = path.suffix.lower()
    lang = {".py": "Python", ".r": "R", ".sh": "Shell", ".ipynb": "Notebook"}.get(ext, ext)
    findings: list[tuple[str, str]] = []

    if ext == ".ipynb":
        try:
            nb = json.loads(content)
            cells = nb.get("cells", [])
            code_lines: list[str] = []
            line_to_raw: dict[int, int] = {}
            prev_exec = None
            out_of_order_cells: list[str] = []
            for c_i, cell in enumerate(cells, 1):
                if cell.get("cell_type") != "code":
                    continue
                ex_cnt = cell.get("execution_count")
                if isinstance(ex_cnt, int):
                    if prev_exec is not None and ex_cnt < prev_exec:
                        out_of_order_cells.append(f"Celda {c_i} (exec={ex_cnt} < {prev_exec})")
                    prev_exec = ex_cnt
                src = cell.get("source", [])
                cell_lines = src.splitlines() if isinstance(src, str) else [str(x).rstrip("\n") for x in src]
                for cl in cell_lines:
                    code_lines.append(cl)
                    snippet = cl.strip()[:40]
                    raw_hit = next((r_idx for r_idx, r_ln in enumerate(lines, 1) if snippet and snippet in r_ln), 1) if snippet else 1
                    line_to_raw[len(code_lines)] = min(raw_hit, max_raw_lines)
            if out_of_order_cells:
                findings.append((":L1", f"Ejecución fuera de orden en notebook Jupyter: {', '.join(out_of_order_cells[:4])}."))
            if code_lines:
                findings.extend(_scan_static_code_lines(
                    code_lines,
                    lambda idx, _ln: f":L{line_to_raw.get(idx, 1)}",
                    is_python=True,
                ))
        except Exception as exc:
            findings.append((":L1", f"No se pudo analizar JSON del notebook: {type(exc).__name__}."))
        exec_result = {"ran": False, "sandbox": "static-only", "reason": "Celdas de notebook Jupyter auditadas estáticamente sin ejecución."}
    else:
        findings.extend(_scan_static_code_lines(
            lines,
            lambda idx, _ln: f":L{min(idx, max_raw_lines)}",
            is_python=(ext == ".py"),
        ))
        exec_result = None
        if ext == ".py" and not any("Error de sintaxis" in desc for _, desc in findings):
            exec_result = run_python_sandboxed(path, rel_path, folder)
            if exec_result.get("ran") and exec_result.get("returncode", 0) != 0:
                findings.append((
                    f":L1-L{max_raw_lines}",
                    f"La ejecución aislada falló con código {exec_result['returncode']}: {exec_result.get('stderr', '')[:180]}",
                ))
        elif ext == ".r":
            exec_result = {
                "ran": False,
                "sandbox": "static-only",
                "reason": "El código R se auditó estáticamente; esta versión no lo ejecuta sin un sandbox R aislado.",
            }

    for loc, desc in findings:
        registry.register_citation(rel_path, loc, desc)

    return CodeArtifact(
        rel_path=rel_path,
        language=lang,
        line_count=max_raw_lines,
        content=content,
        static_findings=findings,
        execution_result=exec_result,
    )


def extract_paper_title_and_doi(main_pdf: PdfArtifact | None, readme_text: str, folder_name: str) -> tuple[str, str]:
    doi = ""
    m_doi = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", readme_text)
    if not m_doi and main_pdf and main_pdf.pages:
        m_doi = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", main_pdf.pages[0].text)
    if m_doi:
        doi = m_doi.group(0).rstrip(".,;)")

    for ln in readme_text.splitlines():
        if ln.startswith("# "):
            return ln[2:].strip(), doi

    if main_pdf and main_pdf.pages:
        lines = main_pdf.pages[0].lines[:18]
        stop = next((i for i, ln in enumerate(lines) if re.fullmatch(r"abstract|introduction|background", ln.strip(), re.I)), len(lines))
        candidates = [
            ln for ln in lines[:stop]
            if len(ln) >= 12 and not re.search(
                r"(journal|volume|copyright|downloaded|proc\.\s*natl|original\s+article|research\s+article)",
                ln,
                re.I,
            )
        ]
        if candidates:
            return candidates[0], doi
    return folder_name, doi


def ingest_paper_folder(
    folder: Path,
    manifest_by_rel: dict[str, dict[str, str]] | None = None,
    collection_root: Path | None = None,
) -> PaperBundle:
    paper_id = folder.name
    registry = EvidenceRegistry(paper_id=paper_id)
    file_hashes: dict[str, str] = {}
    readme_path = folder / "README.md"
    readme_text = ""
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8-sig", errors="replace")
        lines = readme_text.splitlines()
        registry.valid_files.add("README.md")
        registry.line_counts["README.md"] = max(1, len(lines))
        registry.register_citation("README.md", f":L1-L{max(1, len(lines))}", clean_ws(readme_text[:240]))
        file_hashes["README.md"] = sha256_file(readme_path)

    main_pdf: PdfArtifact | None = None
    supplement_pdfs: list[PdfArtifact] = []
    tables: list[TableArtifact] = []
    pdf_tables: list[TableArtifact] = []
    code_files: list[CodeArtifact] = []
    doc_files: dict[str, str] = {}
    manifest_checks: list[dict[str, Any]] = []

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        rel = path.relative_to(folder).as_posix()
        digest = file_hashes.get(rel) or sha256_file(path)
        file_hashes[rel] = digest

        if manifest_by_rel and collection_root:
            coll_rel = path.relative_to(collection_root).as_posix()
            if coll_rel in manifest_by_rel and manifest_by_rel[coll_rel].get("sha256"):
                expected = manifest_by_rel[coll_rel]["sha256"].strip().lower()
                manifest_checks.append({
                    "file": rel,
                    "expected_sha256": expected,
                    "actual_sha256": digest.lower(),
                    "match": (expected == digest.lower()),
                    "material_type": manifest_by_rel[coll_rel].get("material_type", ""),
                })

        if rel == "README.md":
            continue

        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                is_supp = (rel != "paper.pdf")
                pdf_art, emb_tbls = read_pdf_artifact(path, rel, registry, is_supplement=is_supp)
                pdf_tables.extend(emb_tbls)
                if rel == "paper.pdf" or (main_pdf is None and not is_supp):
                    main_pdf = pdf_art
                else:
                    supplement_pdfs.append(pdf_art)
            elif ext in {".csv", ".tsv"}:
                tables.extend(load_csv_artifact(path, rel, registry))
            elif ext == ".xlsx":
                tables.extend(load_xlsx_artifacts(path, rel, registry))
            elif ext == ".xls":
                tables.extend(load_xls_artifacts(path, rel, registry))
            elif ext in {".rda", ".rds", ".rdata"}:
                tables.extend(load_rda_artifacts(path, rel, registry))
            elif ext in {".py", ".r", ".sh", ".ipynb"}:
                code_files.append(audit_code_file(path, rel, folder, registry))
            elif ext in {".rd", ".txt", ".names", ".md", ".json", ".yaml", ".yml"} or path.name in {"DESCRIPTION", "LICENSE"}:
                txt = path.read_text(encoding="utf-8-sig", errors="replace")
                ln_cnt = max(1, len(txt.splitlines()))
                registry.valid_files.add(rel)
                registry.line_counts[rel] = ln_cnt
                registry.register_citation(rel, f":L1-L{ln_cnt}", clean_ws(txt[:200]))
                doc_files[rel] = txt
        except Exception as exc:
            registry.valid_files.add(rel)
            doc_files[rel] = f"[Error de lectura: {type(exc).__name__}: {exc}]"

    # Conserva las tablas de datos y también las tablas incrustadas extraídas del PDF
    all_tables = tables + pdf_tables
    title, doi = extract_paper_title_and_doi(main_pdf, readme_text, paper_id)

    bundle = PaperBundle(
        paper_id=paper_id,
        folder=folder,
        title=title,
        doi=doi,
        readme_text=readme_text,
        file_hashes=file_hashes,
        manifest_checks=manifest_checks,
        main_pdf=main_pdf,
        supplement_pdfs=supplement_pdfs,
        tables=all_tables,
        code_files=code_files,
        doc_files=doc_files,
        registry=registry,
    )

    corpus_texts: list[tuple[str, str]] = []
    if readme_text:
        for ln_i, ln in enumerate(readme_text.splitlines(), 1):
            if CONTROLLED_REPOS_RE.search(ln) or re.search(
                r"(verification page during assembly|could not be verified|controlled access|does not list a separate)",
                ln,
                re.I,
            ):
                c_ln = registry.register_citation("README.md", f":L{ln_i}", clean_ws(ln))
                cleaned_ln = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean_ws(ln)).strip("- ")
                if 12 < len(cleaned_ln) < 340:
                    bundle.controlled_access_notes.append((c_ln, cleaned_ln))
        corpus_texts.append((registry.register_citation("README.md", f":L1-L{registry.line_counts['README.md']}"), readme_text))

    if main_pdf:
        for pg in main_pdf.pages:
            c_pg = registry.register_citation(main_pdf.rel_path, f"p.{pg.page}")
            corpus_texts.append((c_pg, pg.text))
    for sp in supplement_pdfs:
        for pg in sp.pages:
            c_sp = registry.register_citation(sp.rel_path, f"p.{pg.page}")
            corpus_texts.append((c_sp, pg.text))

    for _, txt in corpus_texts:
        bundle.detected_genes.update(KNOWN_BIOMARKERS_RE.findall(txt))
        bundle.detected_snps.update(SNP_TOKEN_RE.findall(txt))
        for cohort_name, pat in COHORT_PATTERNS.items():
            if pat.search(txt):
                bundle.detected_cohorts.add(cohort_name)

    for tb in all_tables:
        for col in tb.df.columns:
            if re.search(r"\b(gene|symbol|biomarker|analyte|protein|target)\b", str(col), re.I):
                vals = tb.df[col].dropna().astype(str).head(600)
                for v in vals:
                    base_g = v.split("@@")[0].strip()
                    if re.fullmatch(r"[A-Z][A-Z0-9-]{2,9}", base_g) and not base_g.isdigit():
                        bundle.detected_genes.add(base_g)

    return bundle


def ingest_collection(collection_path: Path) -> tuple[list[PaperBundle], dict[str, Any]]:
    collection_path = collection_path.resolve()
    if not collection_path.exists():
        raise FileNotFoundError(f"Ruta de colección inexistente: {collection_path}")

    if (collection_path / "AI_Robotix_Hackathon_Papers").is_dir():
        collection_path = collection_path / "AI_Robotix_Hackathon_Papers"

    manifest_by_rel: dict[str, dict[str, str]] = {}
    sources_csv = collection_path / "sources.csv"
    if sources_csv.is_file():
        with sources_csv.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("file"):
                    manifest_by_rel[row["file"].strip()] = row

    if (collection_path / "paper.pdf").is_file():
        paper_dirs = [collection_path]
    else:
        paper_dirs = sorted(
            d for d in collection_path.iterdir()
            if d.is_dir() and not d.name.startswith(".")
            and (any(d.rglob("*.pdf")) or (d / "data").is_dir() or (d / "README.md").is_file())
        )

    if not paper_dirs:
        raise ValueError(f"No se encontraron carpetas de estudios científicos dentro de {collection_path}")

    bundles, ingestion_seconds = [], {}
    for directory in paper_dirs:
        started = time.monotonic()
        bundle = ingest_paper_folder(directory, manifest_by_rel, collection_path)
        bundles.append(bundle)
        ingestion_seconds[bundle.paper_id] = round(time.monotonic() - started, 6)
    meta = {
        "collection_root": str(collection_path),
        "collection_name": collection_path.name,
        "paper_count": len(bundles),
        "has_manifest": sources_csv.is_file(),
        "per_paper_ingestion_seconds": ingestion_seconds,
    }
    return bundles, meta
