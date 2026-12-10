"""An incomplete positive-only cohort cannot certify a population fraction."""
import unittest
import pandas as pd

from engine.ingestion import EvidenceRegistry, TableArtifact
from engine.verification.patients import patient_components
from engine.verification.measurements import OPEN


class PositiveCohortCoverageTests(unittest.TestCase):
    def fixture(self):
        table=TableArtifact('paper.pdf','pdf_table','p.2 Table 7 (patient records)',1,
                            pd.DataFrame({'Patient ID':['A1','B2','C3']}),
                            title_note='Table 7. Characteristics of sarcoma patients with XYZ1 mutations')
        reg=EvidenceRegistry('new',pdf_page_counts={'paper.pdf':3})
        text='In total, 5 of 20 sarcomas (25%) analyzed had alterations in XYZ1.'
        return table,reg,text

    def test_subset_reports_exact_ids_and_preserves_uncertainty(self):
        table,reg,text=self.fixture()
        parts=patient_components(text,[table],reg,'source')
        self.assertEqual([p.verdict for p in parts],[OPEN])
        self.assertIn('3 identificadores únicos',parts[0].calculation)
        self.assertIn('5/20',parts[0].calculation)
        self.assertTrue(reg.validate_citation(parts[0].citations[-1]))

    def test_numeric_agreement_or_perturbation_cannot_certify_population(self):
        table,reg,text=self.fixture()
        for change in ['3 of 20','50 of 200','5 of 10']:
            parts=patient_components(text.replace('5 of 20',change),[table],reg,'source')
            self.assertEqual([p.verdict for p in parts],[OPEN])

    def test_missing_duplicate_and_mismatched_population_or_gene(self):
        table,reg,text=self.fixture()
        for bad in ['In total, 5 of 20 gliomas (25%) analyzed had alterations in XYZ1.',
                    text.replace('XYZ1','XYZ2')]:
            self.assertIsNone(patient_components(bad,[table],reg,'source'))
        table.df.loc[2,'Patient ID']='B2'
        self.assertIn('repetidos',patient_components(text,[table],reg,'source')[0].calculation)
        table.df.loc[2,'Patient ID']=None
        self.assertIn('ausentes',patient_components(text,[table],reg,'source')[0].calculation)
        self.assertIsNone(patient_components(text,[],reg,'source'))


if __name__=='__main__':unittest.main()
