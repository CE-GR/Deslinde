"""Regressions for whole-claim verification, evidence scope and JSON provenance."""
from dataclasses import asdict
from tests.paths import DATA_ROOT, requiere_datos
from statistics import median
import unittest

from engine.ai.sentence_classifier import ScientificSentenceClassifier
from engine.ingestion import EvidenceRegistry, ingest_paper_folder
from engine.verification.measurements import Component, OPEN, YES, enforce_verified_trace, diagnostic_sources
from engine.verification.cohen_results import median_performance_components
from engine.verifier import ClaimAudit, review_paper


class VerificationContractTests(unittest.TestCase):
    def setUp(self):
        self.registry = EvidenceRegistry('audit', pdf_page_counts={'paper.pdf': 1},
                                         line_counts={'data.csv': 3})
        self.paper = self.registry.register_citation('paper.pdf', 'p.1')
        self.data = self.registry.register_citation('data.csv', ':L2-L3')

    def decide(self, parts, ops=True):
        claim = ClaimAudit(1, 'Mean score was 3.', self.paper, YES, '', [self.paper, self.data],
                           components=parts)
        if ops:
            claim.execution_trace['operators'] = [
                dict(operator='mean', status='components_returned', component_count=len(parts))]
        enforce_verified_trace(claim, self.registry)
        return claim

    def test_table_comparison_kept_but_whole_claim_abstains(self):
        for level in ('reported_result_crosscheck', 'table_agreement', 'reported_table_concordance'):
            part = Component('Reported mean', YES, 'Table 1 reports 3.', [self.data], level)
            c = self.decide([part])
            self.assertEqual(c.verdict, OPEN)
            self.assertEqual(c.components[0].verdict, YES)

    def test_missing_component_operator_calculation_or_input_abstains(self):
        valid = Component('Mean', YES, '(2 + 4) / 2 = 3', [self.data])
        self.assertEqual(self.decide([valid]).verdict, YES)
        self.assertEqual(self.decide([valid], ops=False).verdict, OPEN)
        for parts in ([], [Component('Mean', YES, '', [self.data])],
                      [Component('Mean', YES, '3', [self.paper])],
                      [Component('Mean', YES, '3', [self.registry.register_citation('data.csv', '')])],
                      [Component('Mean', YES, '3', ['[audit | data.csv:L500]'])]):
            self.assertEqual(self.decide(parts).verdict, OPEN)


ROOT = DATA_ROOT / 'AI_Robotix_Hackathon_Papers'


@requiere_datos(ROOT)
class StarterContractTests(unittest.TestCase):
    def test_controls_by_text_and_full_median_trace(self):
        model = ScientificSentenceClassifier()
        controls = {'01_': 'The genotype score resulted in the appropriate risk reclassification',
                    '02_': 'The median sensitivity of CancerSEEK among the eight cancer types evaluated',
                    '05_': 'By contrast, global shifts in transcription in oligodendrocytes'}
        for prefix, start in controls.items():
            bundle = ingest_paper_folder(next(ROOT.glob(prefix + '*')))
            review, _ = review_paper(bundle, model)
            claim, = [c for c in review.claims if c.claim_text.startswith(start)]
            self.assertEqual(claim.verdict, OPEN, claim.claim_text)
            if prefix != '02_':
                continue
            self.assertTrue(any('NIR' in p.calculation and p.verdict == OPEN for p in claim.components))
            self.assertEqual(sum(p.verdict == YES for p in claim.components), 3)
            target, = [c for c in review.claims if c.claim_text.startswith('The median performance among')]
            self.assertEqual(target.verdict, YES)
            part, = asdict(target)['components']
            operands = part['operands']
            groups = operands['by_tumor_type']
            self.assertEqual(len(groups), 8)
            self.assertEqual(sum(r['cases'] for r in groups.values()), 1005)
            self.assertEqual(median(100*r['positive']/r['cases'] for r in groups.values()), operands['percent'])
            self.assertEqual(round(operands['percent'], 2), 70.47)
            self.assertTrue(any('Table S4!' in c for c in part['citations']))
            context = bundle.main_pdf.pages[2].text
            args = (context, diagnostic_sources(bundle), bundle, target.source_citation)
            altered = median_performance_components(target.claim_text.replace('70%', '75%'), *args)
            self.assertEqual(altered[0].verdict, 'Contradicho')
            missing = median_performance_components(target.claim_text, context, [], bundle, target.source_citation)
            self.assertEqual(missing[0].verdict, OPEN)
