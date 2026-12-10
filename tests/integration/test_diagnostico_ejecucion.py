"""Diagnostics must explain real records without promoting claims or using IDs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import pandas as pd
from engine.diagnostico_ejecucion import attach_diagnostics, summarize_diagnostics
from engine.ingesta import EvidenceRegistry, TableArtifact
from engine.verification.mediciones import Component, YES, NO, OPEN
from engine.verificador import ClaimAudit


def fixture(paper_id='unseen_materials_772'):
    registry=EvidenceRegistry(paper_id,valid_files={'paper.pdf','data/measurements.csv'},pdf_page_counts={'paper.pdf':1},line_counts={'data/measurements.csv':4})
    table=TableArtifact('data/measurements.csv','csv','',1,pd.DataFrame({'specimen_id':['a','b','c'],'flux':[1,2,3]}))
    b=NS(paper_id=paper_id,registry=registry,main_pdf=NS(),tables=[table],code_files=[],file_hashes={'paper.pdf':'abc','data/measurements.csv':'def'})
    cite=registry.register_citation('paper.pdf','p.1')
    c=ClaimAudit(1,'The adjusted flux increased by 20% (P = 0.03).',cite,OPEN,'Original unresolved rationale',[cite],
        components=[Component('P = 0.03',OPEN,'Falta reproducir el contraste con su hipótesis nula y método.',[cite])],
        execution_trace={'operators':[{'operator':'example','status':'no_components_returned','component_count':0}]})
    r=NS(paper_id=paper_id,claims=[c],metrics_snapshot={})
    return b,r,c


class ExecutionDiagnosticTests(unittest.TestCase):
    def test_records_do_not_change_scientific_decisions(self):
        b,r,c=fixture();before=deepcopy((c.verdict,c.components,c.claim_text,c.evidence_citations))
        attach_diagnostics(b,r)
        self.assertEqual(before,(c.verdict,c.components,c.claim_text,c.evidence_citations))
        self.assertEqual(c.diagnosis['primary_blocker'],'statistical_design_unresolved')
        self.assertFalse(c.diagnosis['uses_development_profiles'])
        self.assertTrue(c.diagnosis['schema_candidates'])
        self.assertEqual(c.execution_trace['original_rationale'],'Original unresolved rationale')

    def test_diagnosis_does_not_depend_on_paper_name(self):
        outputs=[]
        for name in ['sixth_paper_new_field','any_renamed_input']:
            b,r,c=fixture(name);attach_diagnostics(b,r)
            outputs.append((c.rationale,c.diagnosis['primary_blocker'],c.diagnosis['schema_query_tokens']))
        self.assertEqual(*outputs)

    def test_missing_named_file_changes_when_file_is_present(self):
        b,r,c=fixture();c.claim_text='The archive.csv file contains 10 records.';c.components=[]
        attach_diagnostics(b,r)
        self.assertEqual(c.diagnosis['primary_blocker'],'input_not_located')
        b.file_hashes['data/archive.csv']='present'
        attach_diagnostics(b,r)
        self.assertEqual(c.diagnosis['primary_blocker'],'verifier_limit')
        self.assertEqual(c.verdict,OPEN)
        self.assertEqual(c.diagnosis['file_queries'][0]['status'],'present_in_manifest')

    def test_failed_schema_matching_is_not_claimed_as_missing_data(self):
        b,r,c=fixture();c.claim_text='Magnetic resonance was observed in the alloy.';c.components=[]
        attach_diagnostics(b,r)
        self.assertEqual(c.diagnosis['schema_candidates'],[])
        self.assertEqual(c.diagnosis['blocker_categories'],['verifier_limit'])
        self.assertIn('No se ha demostrado una ausencia',c.rationale)

    def test_partial_progress_and_multiple_blockers_are_separate(self):
        b,r,c=fixture()
        c.components.extend([Component('Mean',YES,'Calculated 2',[c.source_citation]),
                             Component('Alcance clínico',OPEN,'Falta comprobar interpretación clínica',[c.source_citation])])
        attach_diagnostics(b,r)
        self.assertEqual(c.diagnosis['progress'],'partial')
        self.assertEqual(set(c.diagnosis['blocker_categories']),{'statistical_design_unresolved','scope_unresolved'})
        summary=summarize_diagnostics([r])
        self.assertEqual(summary['progress'],{'partial':1})
        self.assertEqual(sum(sum(row.values()) for row in summary['primary_cross_table'].values()),1)
        self.assertEqual(sum(summary['all_blocker_memberships'].values()),2)

    def test_table_agreement_is_not_renamed_raw_reproduction(self):
        b,r,c=fixture();c.components.append(Component('Published mean',YES,'Table agrees',[c.source_citation],'table_agreement'))
        attach_diagnostics(b,r)
        self.assertEqual(c.diagnosis['supported_component_levels'],{'table_agreement':1})
        self.assertEqual(c.verdict,OPEN)

    def test_resolved_claims_keep_their_rationale_and_verdict(self):
        for verdict,axis in [(YES,'verified'),(NO,'contradicted')]:
            b,r,c=fixture();c.verdict=verdict
            attach_diagnostics(b,r)
            self.assertEqual(c.rationale,'Original unresolved rationale')
            self.assertEqual(c.diagnosis['progress'],axis)
            self.assertEqual(c.diagnosis['blocker_categories'],[])

    def test_module_has_no_development_profile_dependencies(self):
        from engine import diagnostico_ejecucion
        text=Path(diagnostico_ejecucion.__file__).read_text()
        for forbidden in ['diagnostico58','Meigs','Cohen','Parsons','Strittmatter','Mathys','/home/brau','AI_Robotix_Hackathon_Papers']:
            self.assertNotIn(forbidden,text)


if __name__=='__main__':unittest.main()
