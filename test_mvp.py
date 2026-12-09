"""Pruebas unitarias y de errores plantados sobre artículos sintéticos inéditos (Deslinde Final)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from clasificador import ScientificSentenceClassifier, decompose_compound_claim
from coleccion import synthesize_collection
from deslinde import run_collection_audit
from entrenar_clasificador import csabstruct_unique_abstracts_by_split
from ingesta import EvidenceRegistry, PdfArtifact, PageRecord, PaperBundle, TableArtifact, audit_code_file, ingest_paper_folder, run_python_sandboxed
from verificador import NON_FINDING_RE, audit_cited_table_claim, audit_tabular_data, build_paper_claims, cited_table_pdf_pages, is_figure_axis_or_banner_noise, parse_number_tokens, parse_reported_range, referenced_table_artifacts, review_paper


def _make_pdf_text_bytes(text: str) -> bytes:
    """Genera un PDF mínimo válido sin dependencias pesadas usando reportlab."""
    from io import BytesIO
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    y = 750
    for line in text.splitlines():
        c.drawString(45, y, line[:100])
        y -= 14
        if y < 50:
            c.showPage()
            y = 750
    c.save()
    return buf.getvalue()


class DeslindeFinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = ScientificSentenceClassifier()

    def test_classifier_and_compound_split(self):
        c_find = self.clf.classify(
            "After multivariable adjustment, the biomarker was no longer statistically significant (HR 1.04, P = 0.52).",
            page=3, total_pages=8, section="Results",
        )
        self.assertEqual(c_find.role, "finding")
        self.assertTrue(c_find.is_null_or_negative)

        c_bg = self.clf.classify(
            "Previous studies have long suggested that chronic inflammation precedes metabolic dysfunction (14).",
            page=1, total_pages=8, section="Introduction",
        )
        self.assertEqual(c_bg.role, "background")

        c_meth = self.clf.classify(
            "Methods We genotyped 1200 patients using standard PCR protocols and adjusted for age.",
            page=2, total_pages=8, section="Methods",
        )
        self.assertEqual(c_meth.role, "method")

        c_protocol = self.clf.classify(
            "After transfer, the membrane was incubated in blotto at room temperature for 1 hr.",
            page=3, total_pages=8, section="Results",
        )
        self.assertEqual(c_protocol.role, "method")

        core, comp = decompose_compound_claim(
            "Our model achieves 28.4 BLEU on the test set, improving over the existing best results by over 2 BLEU."
        )
        self.assertIn("28.4 BLEU", core)
        self.assertIn("improving over", comp)

    def test_classifier_adversarial_rhetorical_boundaries(self):
        cases = [
            ("Previous studies have reported an association between APOE and Alzheimer disease.", "background"),
            ("Prior work has long suggested that inflammation contributes to disease progression.", "background"),
            ("The disease remains a leading cause of mortality worldwide.", "background"),
            ("We used logistic regression to adjust for age and sex.", "method"),
            ("The complete dataset is available in the supplementary materials.", "other"),
            ("Error bars indicate 95% confidence intervals.", "other"),
            ("We observed a 12% reduction in mortality after treatment (P = 0.01).", "finding"),
            ("No significant difference was found between treatment and control groups (P = 0.72).", "finding"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(self.clf.classify(sentence, 3, 8, "Results").role, expected)

    def test_classifier_empty_text_abstains_as_other(self):
        for sentence in ("", "  \n\t "):
            with self.subTest(sentence=repr(sentence)):
                result = self.clf.classify(sentence, 1, 1, "Text")
                self.assertEqual(result.role, "other")
                self.assertEqual(result.finding_prob, 0.0)
                self.assertFalse(result.has_quantitative_core)

    def test_csabstruct_exact_duplicate_split_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {
                "train": [
                    ("train_shared", ["Shared abstract sentence with sufficient text."]),
                    ("train_only", ["Unique training abstract with enough words."]),
                    ("cross_shared", ["Cross split abstract is repeated exactly."]),
                ],
                "validation": [
                    ("val_shared", ["Shared abstract sentence with sufficient text."]),
                    ("val_only", ["Unique validation abstract with enough words."]),
                    ("cross_shared_val", ["Cross split abstract is repeated exactly."]),
                ],
                "test": [
                    ("test_shared", ["Shared abstract sentence with sufficient text."]),
                    ("test_only", ["Unique held out abstract with enough words."]),
                    ("cross_shared_test", ["Cross split abstract is repeated exactly."]),
                ],
            }
            paths = {}
            for split, examples in rows.items():
                path = root / f"{split}.parquet"
                pd.DataFrame({
                    "abstract_id": [row[0] for row in examples],
                    "sentences": [row[1] for row in examples],
                }).to_parquet(path)
                paths[split] = path
            keep, removed = csabstruct_unique_abstracts_by_split(paths)
            self.assertEqual(keep["test"], {"test_shared", "test_only", "cross_shared_test"})
            self.assertEqual(keep["validation"], {"val_only"})
            self.assertEqual(keep["train"], {"train_only"})
            self.assertEqual(removed, {"train": 2, "validation": 2, "test": 0})

    def test_aggregate_proportions_do_not_create_inferential_contradictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Allele Frequency Comparison\nAbstract\n"
                "The allele frequency was 0.50 in 30 affected people and 0.16 in 91 controls (Z = 2.44, P = 0.014).\n"
            ))
            (root / "data" / "frequency.csv").write_text(
                "group,people,reported_e4_allele_frequency\n"
                "affected,30,0.50\ncontrols,91,0.16\n"
            )
            bundle = ingest_paper_folder(root)
            checks, facts, problems, missing = [], [], [], []
            audit_tabular_data(bundle, checks, facts, problems, missing)
            self.assertFalse(any("z_mismatch" in c.tags for c in checks))
            self.assertFalse(any("Discrepancia estadística" in p[0] for p in problems))
            self.assertTrue(any(c.category == "not_run" and "recalculó z" in c.summary.lower() for c in checks))

    def test_apoe_e4_aggregate_frequency_supports_direction_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "APOE-e4 and Familial Alzheimer Disease\nAbstract\n"
                "The association of the APOE-e4 allele with familial Alzheimer disease was significantly increased compared to population controls.\n"
            ))
            (root / "data" / "alleles.csv").write_text(
                "allele,familial_alzheimers_frequency,study_controls_frequency\n"
                "E2,0.04,0.10\nE3,0.44,0.73\nE4,0.52,0.16\n"
            )
            bundle = ingest_paper_folder(root)
            checks, facts = [], []
            claims, _mode, _selection = build_paper_claims(bundle, self.clf, checks, facts)
            apoe = next(c for c in claims if "APOE-e4" in c.claim_text)
            self.assertEqual(apoe.verdict, "No se puede evaluar")
            self.assertIn("0.52", apoe.rationale)
            self.assertIn("0.16", apoe.rationale)
            self.assertIn("significancia estadística", apoe.rationale)

    def test_corrupted_ocr_claim_is_skipped_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            root.mkdir()
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Allele Frequency Study\nAbstract\n"
                "The alele frequency was 0.50 t 0.06 in affected patients, a highly significant result.\n"
            ))
            bundle = ingest_paper_folder(root)
            checks, facts = [], []
            claims, _mode, selection = build_paper_claims(bundle, self.clf, checks, facts)
            self.assertEqual(selection["selected_count"], 0)
            self.assertFalse(any("0.50 t 0.06" in c.claim_text for c in claims))
            self.assertTrue(any("OCR" in c.summary and c.category == "not_run" for c in checks))

    def test_explicit_supplement_table_reference_resolves_and_checks_counts(self):
        df = pd.DataFrame({
            "Protein": [f"P{i}" for i in range(41)],
            "Evaluated in this study": ["Yes"] * 39 + ["No"] * 2,
            "Included in CancerSEEK test": ["Yes"] * 39 + ["No"] * 2,
        })
        table = TableArtifact(
            rel_path="data/supplementary_tables_S1_to_S11.xlsx",
            source_kind="xlsx",
            sheet_or_object="Table S3",
            header_line=3,
            df=df,
            title_note="Table S3. Protein biomarkers analyzed and included in CancerSEEK test.",
            excel_range="A3:C44",
        )
        bundle = SimpleNamespace(tables=[table], registry=EvidenceRegistry("study"))
        text = "We found 39 proteins reproducibly evaluated (Table S3)."
        resolved = referenced_table_artifacts(bundle, text)
        self.assertEqual(len(resolved), 1)
        summaries, citations, related = audit_cited_table_claim(text, resolved, bundle)
        matching_counts = [x for x in summaries if "39 registros marcados" in x]
        self.assertEqual(len(matching_counts), 1)
        self.assertIn("Evaluated in this study", matching_counts[0])
        self.assertTrue(citations)

    def test_test_degree_number_is_not_misread_as_evidence_count(self):
        df = pd.DataFrame({"Test result": ["Yes", "Yes", "No"]})
        table = TableArtifact(
            rel_path="data/supplementary_table_02.xlsx",
            source_kind="xlsx",
            sheet_or_object="Differential expression",
            header_line=1,
            df=df,
            title_note="Differential expression results",
        )
        bundle = SimpleNamespace(tables=[table], registry=EvidenceRegistry("study"))
        claim = "A two-sided test found an FDR-adjusted result (Supplementary Table 2)."
        resolved = referenced_table_artifacts(bundle, claim)
        summaries, _citations, _related = audit_cited_table_claim(claim, resolved, bundle)
        self.assertFalse(any("2 registros marcados" in x for x in summaries))

    def test_unparsed_main_paper_table_gets_page_citation(self):
        bundle = SimpleNamespace(
            main_pdf=SimpleNamespace(rel_path="paper.pdf", pages=[PageRecord(page=4, text="Table 4. Clinical characteristics by genotype.", raw_text="Table 4. Clinical characteristics by genotype.", lines=[])]),
            registry=EvidenceRegistry("study"),
        )
        pages = cited_table_pdf_pages(bundle, "Mean age differed between groups (Table 4).")
        self.assertEqual(len(pages), 1)
        self.assertIn("paper.pdf p.4", pages[0][1])

    def test_nonfinding_caption_and_data_availability_are_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            root.mkdir()
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Example Study\nAbstract\n"
                "Error bars represent 95% confidence intervals.\n"
                "The complete data set, including all protein levels, is provided in tables S5 and S6.\n"
                "We observed a significant increase in the measured biomarker (P = 0.01).\n"
            ))
            bundle = ingest_paper_folder(root)
            checks, facts = [], []
            claims, _mode, selection = build_paper_claims(bundle, self.clf, checks, facts)
            claim_text = " ".join(c.claim_text for c in claims)
            self.assertNotIn("Error bars represent", claim_text)
            self.assertNotIn("complete data set", claim_text)
            self.assertGreaterEqual(selection["non_finding_sentences_filtered"], 1)
            self.assertTrue(NON_FINDING_RE.search("Error bars represent 95% confidence intervals."))
            self.assertTrue(NON_FINDING_RE.search("The complete data set is provided in Tables S5 and S6."))

    def test_range_parser_requires_explicit_boundaries(self):
        self.assertEqual(parse_reported_range("Sensitivities ranged from 69 to 98% across groups."), ((69.0, 0), (98.0, 0)))
        self.assertIsNone(parse_reported_range("Sensitivity was 70% in the median group."))
        tokens = parse_number_tokens("Mean age was 33 and 53 years (P < 0.001, t test, Table 4).")
        self.assertNotIn(4.0, [value for value, _decimals, _raw in tokens])

    def test_numeric_coincidence_alone_cannot_support_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Coincidental Numbers Study\nAbstract\n"
                "We observed a 17.0% increase in the pathogen-specific clinical outcome.\n"
            ))
            (root / "data" / "unrelated.csv").write_text("unrelated_score\n17.0\n")
            bundle = ingest_paper_folder(root)
            checks, facts = [], []
            claims, _mode, _selection = build_paper_claims(bundle, self.clf, checks, facts)
            claim = next(c for c in claims if "17.0%" in c.claim_text)
            self.assertEqual(claim.verdict, "No se puede evaluar")
            self.assertIn("coincidencia numérica aislada", claim.rationale)

    def test_fraction_from_different_denominator_does_not_support_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "IDH1 Prevalence Study\nAbstract\n"
                "We found IDH1 alterations in 18 of 149 patients (12%).\n"
            ))
            (root / "data" / "table.csv").write_text(
                "Gene,fraction,percent\nIDH1,12/105,11.43\n"
            )
            bundle = ingest_paper_folder(root)
            checks, facts, problems, missing = [], [], [], []
            audit_tabular_data(bundle, checks, facts, problems, missing)
            claims, _mode, _selection = build_paper_claims(bundle, self.clf, checks, facts)
            claim = next(c for c in claims if "IDH1 alterations" in c.claim_text)
            self.assertEqual(claim.verdict, "No se puede evaluar")
            self.assertNotIn("12/105", claim.rationale)

    def test_evidence_registry_rejects_fabricated_citations(self):
        reg = EvidenceRegistry("paper_x")
        c_ok = reg.register_citation("paper.pdf", "p.1", "sample text")
        reg.pdf_page_counts["paper.pdf"] = 3
        self.assertTrue(reg.validate_citation(c_ok))
        self.assertFalse(reg.validate_citation("[paper_x | paper.pdf p.99]"))
        self.assertFalse(reg.validate_citation("[paper_x | ghost_file.csv :L1-L10]"))

    def test_python_script_is_not_run_when_bwrap_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "executed.txt"
            script = root / "probe.py"
            script.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n")
            with patch("ingesta.shutil.which", return_value=None):
                result = run_python_sandboxed(script, "probe.py", root, timeout_s=2)
            self.assertFalse(result["ran"])
            self.assertFalse(marker.exists())
            self.assertIn("no se ejecutó", result["reason"])

    def test_bwrap_study_mount_is_read_only_or_execution_is_blocked(self):
        import shutil

        if not shutil.which("bwrap"):
            self.skipTest("Bubblewrap no está instalado; la prueba de fail-closed está en otro caso.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "should_not_exist.txt"
            script = root / "probe.py"
            script.write_text(
                "from pathlib import Path\n"
                "try:\n"
                "    Path('/study/should_not_exist.txt').write_text('escaped')\n"
                "    print('WRITE_ALLOWED')\n"
                "except OSError:\n"
                "    print('WRITE_BLOCKED')\n"
            )
            result = run_python_sandboxed(script, "probe.py", root, timeout_s=3)
            self.assertFalse(marker.exists())
            if result["ran"]:
                self.assertEqual(result["returncode"], 0, result)
                self.assertIn("WRITE_BLOCKED", result["stdout"])

    def test_bwrap_cannot_reach_host_loopback_listener(self):
        import socket
        import shutil

        if not shutil.which("bwrap"):
            self.skipTest("Bubblewrap no está instalado; la política fail-closed se prueba aparte.")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(0.2)
            port = listener.getsockname()[1]
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                script = root / "probe.py"
                script.write_text(
                    "import socket\n"
                    "try:\n"
                    f"    socket.create_connection(('127.0.0.1', {port}), timeout=0.5)\n"
                    "    print('HOST_LOOPBACK_REACHED')\n"
                    "except OSError:\n"
                    "    print('NETWORK_BLOCKED')\n"
                )
                result = run_python_sandboxed(script, "probe.py", root, timeout_s=3)
                if not result["ran"]:
                    self.skipTest(f"Bubblewrap no está operativo en este entorno: {result.get('reason')}")
                self.assertEqual(result["returncode"], 0, result)
                self.assertIn("NETWORK_BLOCKED", result["stdout"])
                self.assertNotIn("HOST_LOOPBACK_REACHED", result["stdout"])
                with self.assertRaises(TimeoutError):
                    listener.accept()

    def test_bwrap_output_flood_is_bounded_and_terminated(self):
        import shutil

        if not shutil.which("bwrap"):
            self.skipTest("Bubblewrap no está instalado; la política fail-closed se prueba aparte.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "flood.py"
            script.write_text("while True:\n    print('x' * 20000, flush=True)\n")
            result = run_python_sandboxed(script, "flood.py", root, timeout_s=3)
            if not result["ran"]:
                self.skipTest(f"Bubblewrap no está operativo en este entorno: {result.get('reason')}")
            self.assertTrue(result["output_limited"])
            self.assertLessEqual(len(result["stdout"].encode()), 2000)
            self.assertNotEqual(result["returncode"], 0)

    def test_bwrap_wall_clock_timeout_terminates_process_group(self):
        import shutil

        if not shutil.which("bwrap"):
            self.skipTest("Bubblewrap no está instalado; la política fail-closed se prueba aparte.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "hang.py"
            script.write_text("import time\ntime.sleep(10)\n")
            result = run_python_sandboxed(script, "hang.py", root, timeout_s=0.5)
            if not result["ran"]:
                if "Bubblewrap no pudo iniciar" in result.get("reason", ""):
                    self.skipTest(result["reason"])
                self.assertIn("Tiempo límite", result["reason"])
            else:
                self.fail(f"Script suspendido no debía completar: {result}")

    def test_r_scripts_are_static_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "should_not_exist.txt"
            script = root / "analysis.R"
            script.write_text(f"writeLines('executed', {str(marker)!r})\n")
            result = audit_code_file(script, "analysis.R", root, EvidenceRegistry("study"))
            self.assertIsNotNone(result.execution_result)
            self.assertFalse(result.execution_result["ran"])
            self.assertFalse(marker.exists())

    def test_planted_errors_in_code_and_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1 = root / "study_alpha"
            (s1 / "data").mkdir(parents=True)
            (s1 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Alpha Diagnostic Evaluation\n"
                "Abstract\n"
                "We evaluated our blood classifier on 6 synthetic samples.\n"
                "We observed a classification accuracy of 95.0% in the held-out set.\n"
                "Carrier frequency was 0.50 in 30 cases versus 0.16 in 91 controls (Z = 2.44, P = 0.014).\n"
            ))
            (s1 / "data" / "preds.csv").write_text("patient_id,y_true,y_pred\nID_1001,A,A\nID_1002,B,B\nID_1003,A,B\nID_1004,B,A\n")
            (s1 / "data" / "freqs.csv").write_text("group,people,allele_frequency\ncases,30,0.50\ncontrols,91,0.16\n")
            (s1 / "data" / "genes.csv").write_text("gene,point_mutation_count,point_mutation_pct\nTP53,10/20,85\n")
            (s1 / "train.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "accuracy = 0.950\n"
                "scaler = StandardScaler()\n"
                "X_scaled = scaler.fit_transform([[1],[2]])\n"
                "def train_test_split(): pass\n"
                "print('accuracy = 50.0%')\n"
            )

            s2 = root / "study_beta"
            (s2 / "data").mkdir(parents=True)
            (s2 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Beta Replication Study\n"
                "Abstract\n"
                "We evaluated TP53 mutations in an overlapping patient cohort.\n"
            ))
            (s2 / "data" / "cohort.csv").write_text("patient_id,y_true,y_pred\nID_1001,A,A\nID_1002,B,B\nID_1003,A,A\nID_1004,B,B\n")

            out_dir = root / "out"
            res, _ = run_collection_audit(root, out_dir)
            r1 = next(r for r in res["reviews"] if r.paper_id == "study_alpha")

            # Verifica precisión fila a fila y detección de errores aritméticos/de código.
            self.assertTrue(any(c.verdict == "Contradicho" for c in r1.claims))
            self.assertTrue(any("Discrepancias aritméticas k/N" in p[0] for p in r1.documented_problems))
            self.assertTrue(any("fuga de datos" in p[0] or "hardcoded" in p[0] for p in r1.documented_problems))
            self.assertFalse(any("z_mismatch" in c.tags for c in r1.data_checks))
            # Verifica detección de IDs compartidos entre study_alpha y study_beta
            self.assertTrue(any("ID_1001" in s for s in res["synthesis"]["shared_data"]))
            # Verifica resumen <= 150 palabras y 0 citas inválidas
            self.assertLessEqual(len(r1.summary_150w.split()), 150)

            b1 = ingest_paper_folder(s1)
            for cl in r1.claims:
                for cite in cl.evidence_citations:
                    self.assertTrue(b1.registry.validate_citation(cite), f"Cita no validada: {cite}")

    def test_unseen_private_collection_adversarial_errors(self):
        """Simula una colección privada inédita del jurado con errores plantados de expresión,
        tablas renombradas compartidas y afirmaciones opuestas entre artículos."""
        from verificador import value_matches

        # Regresión: 0.5 nunca debe emparejarse con el entero 1 o 5 (ej. '5% SDS')
        self.assertFalse(value_matches(0.5, 1.0, 0))
        self.assertFalse(value_matches(0.5, 5.0, 0))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "priv_01_biomarker_pos"
            p2 = root / "priv_02_biomarker_null"
            p3 = root / "priv_03_expression_flip"
            for p in (p1, p2, p3):
                (p / "data").mkdir(parents=True)

            # Paper 1 y Paper 2 comparten la misma matriz numérica con columnas renombradas pero reportan conclusiones opuestas sobre BRCA1
            (p1 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "BRCA1 Positive Biomarker Study\nAbstract\n"
                "We found a significant improvement in BRCA1 detection sensitivity (85.0%).\n"
            ))
            (p1 / "data" / "metrics_a.csv").write_text("sample_id,score_a,score_b\nS1001,0.91,0.12\nS1002,0.88,0.19\nS1003,0.94,0.08\n")

            (p2 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "BRCA1 Null Validation Study\nAbstract\n"
                "After adjustment, BRCA1 association was no longer statistically significant (P = 0.64).\n"
            ))
            (p2 / "data" / "metrics_renamed.csv").write_text("participant_id,x_val,y_val\nS1001,0.91,0.12\nS1002,0.88,0.19\nS1003,0.94,0.08\n")

            # Paper 3 afirma que BRCA1 está upregulated cuando la tabla registra log2FC = -1.85
            (p3 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Expression Flip Audit\nAbstract\n"
                "We found that BRCA1 was strongly upregulated across tumor samples.\n"
            ))
            (p3 / "data" / "deg.csv").write_text("gene,log2FC,padj\nBRCA1,-1.85,0.002\nTP53,1.20,0.01\n")

            res, _ = run_collection_audit(root, root / "out")
            r3 = next(r for r in res["reviews"] if r.paper_id == "priv_03_expression_flip")
            self.assertTrue(any(c.verdict == "Contradicho" for c in r3.claims))
            self.assertTrue(any("Matriz numérica idéntica" in s for s in res["synthesis"]["shared_data"]))
            self.assertTrue(any("S1001" in s for s in res["synthesis"]["shared_data"]))
            self.assertTrue(any("Contraste de dirección/efecto" in s for s in res["synthesis"]["conflicting_findings"]))

    def test_planted_impossible_2group_z_and_pvalue_is_caught(self):
        """Atrapa un Z/P plantado matemáticamente imposible incluso bajo independencia (mientras respeta Z conservador por agrupamiento)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study_planted_z"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Planted Two-Group Trial\nAbstract\n"
                "The response frequency was 0.26 in 50 cases versus 0.24 in 50 controls (Z = 4.80, P = 0.001).\n"
            ))
            (root / "data" / "trial.csv").write_text("group,people,frequency\ncases,50,0.26\ncontrols,50,0.24\n")
            bundle = ingest_paper_folder(root)
            rev, _ = review_paper(bundle, self.clf)
            self.assertTrue(any("planted_stat_impossibility" in c.tags for c in rev.data_checks))
            self.assertTrue(any(c.verdict == "Contradicho" for c in rev.claims))

    def test_ocr_degraded_abstract_claim_is_rescued_when_backed_by_table(self):
        """Si p.1 tiene artefacto OCR pero sus cifras coinciden exactamente con un CSV local, conserva el hallazgo principal con advertencia."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study_ocr_backed"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Legacy Scan Study\nAbstract\n"
                "The alele frequency in 30 patients was 0.50 t 0.06 versus 0.16 in 91 controls.\n"
            ))
            (root / "data" / "freq.csv").write_text("group,people,allele_frequency\npatients,30,0.50\ncontrols,91,0.16\n")
            bundle = ingest_paper_folder(root)
            rev, _ = review_paper(bundle, self.clf)
            self.assertGreaterEqual(len(rev.claims), 1)
            self.assertEqual(rev.claims[0].verdict, "No se puede evaluar")
            self.assertIn("OCR", rev.claims[0].rationale)

    def test_prose_statcheck_and_grim_detect_internal_contradictions(self):
        from verificador import check_claim_prose_consistency
        # CI cruza 1.0 pero declara P = 0.002
        err_ci = check_claim_prose_consistency("The Wald hazard ratio was 1.32 (95% CI, 0.88 to 1.98; P = 0.002).")
        self.assertIsNotNone(err_ci)
        self.assertIn("statcheck", err_ci.lower())
        # Statcheck universal: ANOVA F, chi-cuadrado y correlación r (psicología, física, economía)
        err_f = check_claim_prose_consistency("Treatment showed a strong effect, F(2, 45) = 1.05, P = 0.002.")
        self.assertIsNotNone(err_f)
        self.assertIn("F(2, 45)", err_f)
        self.assertIsNone(check_claim_prose_consistency("Treatment showed a strong effect, F(2, 45) = 8.50, P = 0.0007."))
        err_chi = check_claim_prose_consistency("Group proportions differed markedly, χ²(3) = 1.20, P = 0.001.")
        self.assertIsNotNone(err_chi)
        self.assertIn("chi2", err_chi)
        err_r = check_claim_prose_consistency("Variables correlated significantly, r(25) = 0.12, P = 0.003.")
        self.assertIsNotNone(err_r)
        self.assertIn("r(25)", err_r)
        self.assertIn("imposible", check_claim_prose_consistency("Correlation reached r(25) = 1.18.") or "")
        # Fracción k/N vs porcentaje errado
        err_frac = check_claim_prose_consistency("Mutations occurred in 14 of 40 patients (55.0%) in the discovery cohort.")
        self.assertIsNotNone(err_frac)
        # Test GRIM universal (unidades científicas generales): 34.2% de 18 = 6.156 (imposible entero)
        err_grim = check_claim_prose_consistency("Success occurred in 34.2% of 18 experiments.")
        self.assertIsNotNone(err_grim)
        self.assertIn("GRIM", err_grim)
        # Caso válido (6/18 = 33.3%) no debe fallar
        self.assertIsNone(check_claim_prose_consistency("Response was observed in 33.3% of 18 patients."))

        # Filtro de rótulos visuales/gráficos sin eliminar hallazgos reales que citan Fig. 3
        chart_dump = (
            "R ES E A RC H | R E PO R T 100% 100% 92% 87% 80% 84% 79% 81% 83% 78% "
            "Accuracy of predictor (%) 72% 63% 60% 63% 46% 44% 40% 39% 0% Fig. 3."
        )
        valid_fig_claim = (
            "Without clinical information, we localized the tumor to two sites in 83% of patients (P < 1e-77) (Fig. 3 and table S8)."
        )
        self.assertTrue(is_figure_axis_or_banner_noise(chart_dump))
        self.assertFalse(is_figure_axis_or_banner_noise(valid_fig_claim))

    def test_statcheck_notation_and_invalid_domains(self):
        from verificador import check_claim_prose_consistency as check
        for text in (
            "We found F(2, 45) = 1.05, P = 1e-5.",
            "We found chi2(3) = 1.2, P <= 2E-4.",
            "We found r(25) = .12, P = .003.",
            "We found t(32.5) = −0.1, P = 1e-9.",
            "We found F(2, 40) = -1, P = .5.",
            "We found r(25) = 1.0001.",
            "We found t(0) = 2, P = .1.",
            "We found P = 1.2.",
            "Response occurred in 42 of 40 patients (105%).",
        ):
            with self.subTest(text=text):
                self.assertIsNotNone(check(text))

    def test_pdf_superscript_pvalues_are_not_read_as_ten(self):
        from verificador import check_claim_prose_consistency as check
        for p in ("10−47", "10-47", "10⁻⁴⁷", "10^{-47}", "3 × 10^-47", "3 × 10⁻⁴⁷"):
            with self.subTest(p=p):
                self.assertIsNone(check(f"We localized the source in 63% of patients (P < {p}, one-sided binomial test)."))
                self.assertIsNotNone(check(f"We found F(2, 45) = 1.05, P = {p}."))

    def test_inferential_passage_needs_more_than_matching_summary(self):
        from clasificador import ClassifiedSentence
        from verificador import VerifiedFact
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes("Inference study\nAbstract\nWe found an effect in 40 subjects."))
            bundle = ingest_paper_folder(root)
            cite = bundle.registry.register_citation("paper.pdf", "p.1")
            fact = VerifiedFact("discrimination", .60, {"statistic", "score"}, [cite], "C statistic = .60", is_aggregate=True)
            for text in (
                "We found a C statistic of 0.60 (P = 0.01).",
                "We found C statistics of 0.60 and 0.80.",
            ):
                bundle.main_pdf.pages = [PageRecord(1, text, text, [text])]
                cs = ClassifiedSentence(text, 1, "Results", "finding", .9, True, False, text, "")
                with patch.object(self.clf, "classify", return_value=cs):
                    claims, _, _ = build_paper_claims(bundle, self.clf, [], [fact])
                self.assertEqual(claims[0].verdict, "No se puede evaluar")

    def test_statcheck_abstains_for_incompatible_assumptions(self):
        from verificador import check_claim_prose_consistency as check
        for text in (
            "The hazard ratio was 1.32 (95% CI, 0.88 to 1.98; P = 0.002).",
            "The weighted response rate was 34.2% of 18 participants.",
            "Approximately 34.2% of 18 participants responded.",
            "Permutation analysis found F(2, 40) = 1.05, P = .001.",
            "Bonferroni corrected P: F(2, 40) = 20.0, P = .3.",
            "Spearman r(25) = .12, P = .003.",
            "A one-tailed test yielded t(20) = -5.0, P = .9999.",
            "Response occurred in 6 of 18 patients (33.3%).",
            "Response occurred in 33.3% of 18 participants.",
            "We reported P < 1.2, a loose upper bound.",
            "We reported P > -0.1, a loose lower bound.",
            "We reported P = 4%.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(check(text))

    def test_statcheck_valid_reference_grid_and_planted_errors(self):
        # 384 casos de referencia, calculados con distribuciones independientes
        # de la extracción textual, y 64 cambios deliberados del valor P.
        from scipy import stats
        from verificador import check_claim_prose_consistency as check
        for df in (5, 10, 25, 50):
            for i in range(1, 25):
                t = i / 4
                r = i / 25
                examples = (
                    (f"t({df}) = {t:.4f}", 2 * stats.t.sf(t, df)),
                    (f"F(2, {df}) = {t:.4f}", stats.f.sf(t, 2, df)),
                    (f"chi2({df}) = {t:.4f}", stats.chi2.sf(t, df)),
                    (f"r({df}) = {r:.4f}", 2 * stats.t.sf(r * (df / (1-r*r))**.5, df)),
                )
                for stat, p in examples:
                    text = f"A two-sided parametric analysis gave {stat}, P = {p:.6g}."
                    with self.subTest(text=text):
                        self.assertIsNone(check(text))
            for i in range(1, 17):
                text = f"We found F(2, {df}) = {i / 100:.2f}, P = 1e-6."
                self.assertIsNotNone(check(text), text)

    def test_figure_filter_retains_real_comparisons(self):
        self.assertFalse(is_figure_axis_or_banner_noise(
            "Response rates were 20%, 30%, 40% and 50%, Fig. 3."
        ))
        self.assertFalse(is_figure_axis_or_banner_noise(
            "We found that A B C D proteins were increased by 30%."
        ))
        self.assertTrue(is_figure_axis_or_banner_noise("100% 80% 60% 40% Accuracy (%) Fig. 3."))
        self.assertTrue(is_figure_axis_or_banner_noise(
            "Patient ID Age Score " + " ".join(f"P{i} {30+i} {i/10}" for i in range(15))
            + " Patient age was calculated at diagnosis."
        ))
        self.assertFalse(is_figure_axis_or_banner_noise(
            "We found the following scores in the validation cohort: " + " ".join(str(i/10) for i in range(15))
        ))

    def test_claim_recovery_preserves_conditions_and_all_candidates(self):
        from clasificador import ClassifiedSentence
        def classifier(text, page, total_pages, section):
            return ClassifiedSentence(text, page, section, "finding", .9, True, False, text, "")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes("Recovery study\nAbstract\nWe found an effect in 40 subjects."))
            bundle = ingest_paper_folder(root)
            sentences = [f"We found a response in {i+10}% of patients in cohort {i}." for i in range(12)]
            sentences += ["We found no response in 10% of patients in cohort 0."]
            sentences += ["We found an improvement of 20% in the validation cohort, " + "under the prespecified measurement conditions " * 8 + "as reported in Table 1."]
            text = " ".join(sentences + [sentences[0]])
            bundle.main_pdf.pages = [PageRecord(1, text, text, [text], sections_found=["Methods", "Results"])]
            with patch.object(self.clf, "classify", side_effect=classifier):
                claims, _, selection = build_paper_claims(bundle, self.clf, [], [])
            self.assertEqual({c.claim_text for c in claims}, set(sentences))
            self.assertEqual(len(claims), 14)
            self.assertFalse(selection["selection_truncated"])
            self.assertEqual(selection["duplicate_candidates_removed"], 1)

    def test_partial_matches_do_not_verify_whole_passage(self):
        from clasificador import ClassifiedSentence
        from verificador import VerifiedFact
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes("Scope Study\nAbstract\nWe found an effect in 40 subjects."))
            bundle = ingest_paper_folder(root)
            cite = bundle.registry.register_citation("paper.pdf", "p.1")
            fact = VerifiedFact("sensitivity", 80, {"sensitivity"}, [cite], "Sensitivity = 80%", is_aggregate=True)
            for text in (
                "We observed sensitivity of 80% and specificity of 95%.",
                "We observed sensitivity of 80%, outperforming existing methods by 10%.",
            ):
                core, comp = decompose_compound_claim(text)
                bundle.main_pdf.pages = [PageRecord(1, text, text, [text])]
                cs = ClassifiedSentence(text, 1, "Results", "finding", .9, True, False, core, comp)
                with patch.object(self.clf, "classify", return_value=cs):
                    claims, _, _ = build_paper_claims(bundle, self.clf, [], [fact])
                self.assertEqual(claims[0].verdict, "No se puede evaluar")

    def test_ipynb_and_excel_formula_audits(self):
        import openpyxl
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study_nb_xl"
            (root / "data").mkdir(parents=True)
            (root / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Notebook and Spreadsheet Audit\nAbstract\n"
                "We evaluated a two-sided model with AUC = 0.880 on 12 patients.\n"
            ))
            nb = {
                "cells": [
                    {"cell_type": "code", "execution_count": 5, "source": ["from scipy.stats import ttest_ind\n", "res = ttest_ind(a, b, alternative='greater')\n"]},
                    {"cell_type": "code", "execution_count": 2, "source": ["auc = 0.880\n"]},
                ],
                "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
            }
            (root / "analysis.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Summary"
            ws.append(["Cohort", "Cases"])
            ws.append(["A", 10])
            ws.append(["B", 15])
            ws.append(["C", 20])
            ws.append(["Total", "=SUM(B2:B3)"])  # excluye B4!
            wb.save(root / "data" / "counts.xlsx")

            bundle = ingest_paper_folder(root)
            rev, _ = review_paper(bundle, self.clf)
            prob_txt = " ".join(p[0] for p in rev.documented_problems)
            self.assertIn("fuera de orden", prob_txt)
            self.assertIn("unilateral", prob_txt)
            self.assertIn("hardcoded", prob_txt)
            self.assertIn("=SUM(B2:B3)", prob_txt)

    def test_microdata_roc_auc_kaplan_meier_cloned_rows_and_partial_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1 = root / "study_km_auc"
            s2 = root / "study_recycled_subset"
            (s1 / "data").mkdir(parents=True)
            (s2 / "data").mkdir(parents=True)

            (s1 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Survival and Score Evaluation\nAbstract\n"
                "The risk score achieved an AUC of 0.900 in 16 patients.\n"
                "Patients in the mutant group had a median survival of 40.0 months versus 12.0 months (log-rank P < 0.05).\n"
            ))
            # 16 pacientes claros con separación fuerte de score y supervivencia, más 2 filas clonadas en variables continuas
            rows_s1 = [
                "patient_id,group,time,event,outcome,risk_score,feat1,feat2,feat3,feat4",
                "P001,mutant,45,1,1,0.95,1.1111,2.2222,3.3333,4.4444",
                "P002,mutant,40,1,1,0.92,1.5111,2.5222,3.5333,4.5444",
                "P003,mutant,50,0,1,0.89,1.8111,2.8222,3.8333,4.8444",
                "P004,mutant,38,1,1,0.85,2.1111,3.2222,4.3333,5.4444",
                "P005,mutant,42,0,1,0.81,2.4111,3.4222,4.4333,5.5444",
                "P006,mutant,36,1,1,0.78,2.7111,3.7222,4.7333,5.7444",
                "P007,mutant,44,1,1,0.74,3.1111,4.2222,5.3333,6.4444",
                "P008,mutant,48,0,1,0.71,3.4111,4.4222,5.4333,6.5444",
                "P009,wild,10,1,0,0.20,4.1111,5.2222,6.3333,7.4444",
                "P010,wild,12,1,0,0.18,4.4111,5.4222,6.4333,7.5444",
                "P011,wild,14,1,0,0.15,4.7111,5.7222,6.7333,7.7444",
                "P012,wild,8,1,0,0.12,5.1111,6.2222,7.3333,8.4444",
                "P013,wild,16,0,0,0.10,5.4111,6.4222,7.4333,8.5444",
                "P014,wild,11,1,0,0.08,5.7111,6.7222,7.7333,8.7444",
                "P015,wild,13,1,0,0.40,1.1111,2.2222,3.3333,4.4444",  # clon continuo de P001!
                "P016,wild,9,1,0,0.35,1.5111,2.5222,3.5333,4.5444",   # clon continuo de P002!
            ]
            (s1 / "data" / "clinical.csv").write_text("\n".join(rows_s1), encoding="utf-8")

            # Estudio 2 recicla 6 filas continuas idénticas sin columna patient_id y con conflicto en P001 si aparece en tabla de etiquetas
            (s2 / "paper.pdf").write_bytes(_make_pdf_text_bytes(
                "Recycled Subset Study\nAbstract\nWe analyzed 6 clinical specimens.\n"
            ))
            rows_s2 = [
                "x1,x2,x3,x4",
                "1.1111,2.2222,3.3333,4.4444",
                "1.5111,2.5222,3.5333,4.5444",
                "1.8111,2.8222,3.8333,4.8444",
                "2.1111,3.2222,4.3333,5.4444",
                "2.4111,3.4222,4.4333,5.5444",
                "2.7111,3.7222,4.7333,5.7444",
            ]
            (s2 / "data" / "subset.csv").write_text("\n".join(rows_s2), encoding="utf-8")
            (s2 / "data" / "labels.csv").write_text("patient_id,diagnosis\nP001_ALT,ok\n", encoding="utf-8")

            res, _ = run_collection_audit(root, root / "out")
            r1 = next(r for r in res["reviews"] if r.paper_id == "study_km_auc")
            self.assertTrue(any("roc_auc" in c.tags for c in r1.data_checks))
            self.assertTrue(any("logrank" in c.tags for c in r1.data_checks))
            self.assertTrue(any("cloned_rows" in c.tags for c in r1.data_checks))
            self.assertTrue(any("Subconjunto numérico reutilizado" in s for s in res["synthesis"]["shared_data"]))


if __name__ == "__main__":
    unittest.main()
