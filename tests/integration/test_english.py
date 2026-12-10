"""English presentation must not alter scientific decisions or source evidence."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from engine.english import english_presentation, english_text
from engine.revision import run_collection_audit
from tests.fixtures import new_paper
from tests.rutas import PROJECT_ROOT


class EnglishPresentationTests(unittest.TestCase):
    def test_original_fields_and_numerical_values_are_unchanged(self):
        source = {
            'verdict': 'No se puede evaluar',
            'claim_text': 'La media fue 12.',
            'context': 'Texto del artículo en español.',
            'citations': ['[study | data/Localización.csv:L2-L5]'],
            'columns': ['Localización', 'media'],
            'calculation': 'La tabla/cálculo local da 70.47% para breast, no la cifra indicada en el pasaje.',
            'rationale': 'Falta reproducir la comparación externa.',
            'value': 70.47,
            'collection_root': '/tmp/datos de pacientes',
            'document_path': '/tmp/Localización de pacientes.pdf',
        }
        original = copy.deepcopy(source)
        translated = english_presentation(source)
        self.assertEqual(source, original)
        for key in ('verdict', 'claim_text', 'context', 'citations', 'columns', 'value', 'collection_root', 'document_path'):
            self.assertEqual(translated[key], original[key])
        self.assertEqual(translated['rationale'], 'The external comparison still requires reproduction.')
        self.assertIn('70.47%', translated['calculation'])
        self.assertIn('breast', translated['calculation'])
        self.assertNotIn('la cifra', translated['calculation'])

    def test_embedded_citations_paths_and_quotations_remain_verbatim(self):
        text = 'Falta reproducir la comparación externa. [paper | datos/Localización.csv:L2] `media de pacientes` «La media fue 12.»'
        translated = english_text(text)
        for literal in ('[paper | datos/Localización.csv:L2]', '`media de pacientes`', '«La media fue 12.»'):
            self.assertIn(literal, translated)
        self.assertTrue(translated.startswith('The external comparison'))

    def test_generated_new_paper_dossier_is_english_and_preserves_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = new_paper(root)
            result, paths = run_collection_audit(folder, root/'review')
            payload = json.loads(paths['collection_json'].read_text())
            review = result['reviews'][0]
            rendered = payload['reviews'][0]
            for original, shown in zip(review.claims, rendered['claims']):
                self.assertEqual(original.claim_text, shown['claim_text'])
                self.assertEqual(original.source_citation, shown['source_citation'])
                self.assertEqual(original.verdict, shown['verdict'])
                self.assertEqual(original.evidence_citations, shown['evidence_citations'])
            self.assertLessEqual(len(rendered['summary_150w'].split()), 150)
            html = paths['html'].read_text()
            self.assertIn('<html lang="en">', html)
            self.assertIn('Main claims and evidence check', html)
            markdown = (paths['dossiers_dir']/f'{review.paper_id}_dossier.md').read_text()
            self.assertIn('## 1. Summary', markdown)
            self.assertIn('## 7. Recommendation', markdown)
            self.assertNotIn(' / Resumen', markdown)

    def test_english_cli_and_legacy_aliases_share_argument_validation(self):
        for entry, flags in [('review.py', ['--input','--output']), ('ejecutar_jurado.py', ['--entrada','--salida'])]:
            with tempfile.TemporaryDirectory() as tmp:
                same = str(Path(tmp))
                run = subprocess.run([sys.executable, str(PROJECT_ROOT/entry), flags[0], same, flags[1], same], capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn('output directory must be separate', run.stderr)
