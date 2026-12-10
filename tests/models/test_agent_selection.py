"""Routing saves inference without changing the numerical verification contract."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from engine.ai.gemini_agent import LocalTools, action_schema, run_claim_agent, run_agent_reviews
from engine.ai.agent_selection import assess_claim, select_claims
from engine.verification.subgroup_ranges import execute_range
from tests.fixtures import fixture, action
from tests.fixtures import new_paper


def binomial_fixture():
    b,c=fixture()
    c.claim_text='The transient detector observed 7 of 12 detections (P = 0.4).'
    local=LocalTools(b)
    citation='[synthetic | methods.txt line 1]'
    local.passages={
        'P1':{'text':c.claim_text,'citation':citation},
        'P2':{'text':'We used an exact binomial test for transient detector observations.','citation':citation},
        'P3':{'text':'The null hypothesis probability was 0.5.','citation':citation},
        'P4':{'text':'The alternative was two-sided.','citation':citation}}
    return b,c,local


class EligibilityTests(unittest.TestCase):
    def test_short_method_sentences_are_preserved_for_agent_only(self):
        from engine.ingestion import ingest_collection
        from engine.ai.evidence_leads import candidate_catalogue
        from tests.fixtures import make_pdf_text_bytes
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'paper.pdf').write_bytes(make_pdf_text_bytes('''Photonic receiver experiment
Abstract
The photonic receiver captured 8 of 10 pulses (exact binomial test, P = 0.167290).
Methods
We used an exact binomial test for photonic receiver pulses.
The null hypothesis probability was 0.6.
The alternative was greater.
'''))
            bundles,_=ingest_collection(folder)
            b=bundles[0];local=LocalTools(b)
            _,c=fixture();c.claim_text='The photonic receiver captured 8 of 10 pulses (exact binomial test, P = 0.167290).'
            self.assertFalse(any(p['text']=='The alternative was greater.' for p in candidate_catalogue(b)))
            self.assertTrue(any(p['text']=='The alternative was greater.' for p in local.passages.values()))
            plan=assess_claim(local,c)
            self.assertTrue(plan['eligible'])
            first_four=' '.join(local.passages[s]['text'] for s in plan['binomial_source_ids'][:4])
            self.assertIn('The alternative was greater.',first_four)
            self.assertIn('null hypothesis probability was 0.6',first_four)

    def test_range_valid_altered_and_missing_data_before_inference(self):
        for mode,expected in [('original',True),('altered',True),('missing',False)]:
            b,c=fixture()
            if mode=='altered':c.claim_text=c.claim_text.replace('25 to','35 to')
            if mode=='missing':b.tables[0].df=b.tables[0].df.drop(columns=['test result'])
            before=deepcopy(c)
            plan=assess_claim(LocalTools(b),c)
            self.assertEqual(plan['eligible'],expected)
            self.assertEqual(c,before,'Selection must not mutate a scientific verdict')

    def test_already_computed_partial_range_is_not_sent_again(self):
        b,c=fixture();c.claim_text=c.claim_text[:-1]+' for which there are no screening tests.'
        local=LocalTools(b)
        c.components=execute_range(c.claim_text,local.sources,c.source_citation)
        plan=assess_claim(local,c)
        self.assertFalse(plan['eligible'])
        self.assertEqual(plan['checks']['calculate_range']['code'],'components_already_checked')

    def test_matching_binomial_method_and_inputs_allow_conditional_review(self):
        b,c,local=binomial_fixture()
        plan=assess_claim(local,c)
        self.assertEqual(plan['operations'],['review_binomial'])
        self.assertEqual(set(plan['binomial_source_ids']),{'P1','P2','P3','P4'})

    def test_missing_null_alternative_counts_or_method_prevents_calls(self):
        for sid in ['P1','P2','P3','P4']:
            b,c,local=binomial_fixture();local.passages.pop(sid)
            self.assertFalse(assess_claim(local,c)['eligible'],sid)

    def test_unrelated_or_negative_binomial_method_does_not_unlock_adjusted_model(self):
        b,c,local=binomial_fixture()
        c.claim_text='The adjusted odds ratio for diabetes risk was 1.12 (P < 0.001).'
        self.assertFalse(assess_claim(local,c)['eligible'])
        b,c,local=binomial_fixture()
        local.passages['P2']['text']=local.passages['P2']['text'].replace('exact binomial','negative binomial')
        self.assertFalse(assess_claim(local,c)['eligible'])

    def test_valid_later_claim_selected_instead_of_first_incompatible_claim(self):
        b,valid=fixture();valid.number=9
        bad=deepcopy(valid);bad.number=1;bad.claim_text='Adjusted regression estimated an odds ratio of 1.12.'
        selected,report=select_claims([b],[NS(claims=[bad,valid])],LocalTools,1)
        self.assertEqual(selected[0][1].number,9)
        self.assertEqual(report['claims_eligible'],1)
        self.assertEqual(report['claims_skipped_incompatible'],1)

    def test_forced_id_cannot_bypass_compatibility(self):
        b,c=fixture();c.claim_text='An adjusted model estimated a hazard ratio of 1.4.'
        selected,report=select_claims([b],[NS(claims=[c])],LocalTools,5,[b.paper_id+':1'])
        self.assertEqual(selected,[])
        self.assertEqual(report['claims_considered'],1)

    def test_unsupported_tool_is_hidden_and_dispatch_rejects_it_anyway(self):
        b,c=fixture()
        class Client:
            model='test';calls=0
            def generate(self,system,context,schema):
                self.calls+=1
                assert 'review_binomial' not in schema['properties']['action']['enum']
                return {'proposal':action('review_binomial')}
        client=Client();record=run_claim_agent(b,c,client)
        self.assertEqual(client.calls,2)
        self.assertEqual(record['trace'][0]['tool_result']['issues'],['tool_not_enabled_for_claim'])
        self.assertEqual(c.verdict,'No se puede evaluar')

    def test_successful_calculation_needs_no_explanatory_model_call(self):
        b,c=fixture()
        class Client:
            model='test';calls=0
            def generate(self,system,context,schema):
                self.calls+=1
                assert self.calls==1
                return {'proposal':action('calculate_range',**context['tool_options']['calculate_range'])}
        client=Client();record=run_claim_agent(b,c,client)
        self.assertEqual(c.verdict,'Verificado')
        self.assertEqual(record['status'],'calculation_completed')

    def test_repeated_search_stops_before_four_inferences(self):
        b,c=fixture()
        class Client:
            model='test';calls=0
            def generate(self,*args):
                self.calls+=1
                return {'proposal':action('search_local',query='unknown missing context')}
        client=Client();record=run_claim_agent(b,c,client)
        self.assertEqual(client.calls,2)
        self.assertEqual(record['status'],'repeated_action')

    def test_no_eligible_case_never_starts_qwen_server_or_network(self):
        from engine.review_engine import run_collection_audit
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);paper=new_paper(root)
            with patch('engine.ai.qwen_agent.qwen_server') as server,patch('engine.ai.qwen_agent.urllib.request.urlopen') as network:
                result,_=run_collection_audit(paper,root/'out',agent_config={'provider':'qwen','manage_qwen_server':True})
            server.assert_not_called();network.assert_not_called()
            self.assertEqual(result['meta']['agent_status'],'skipped_no_compatible_claims')
            self.assertEqual(result['meta']['agent_review']['requests_attempted'],0)
            self.assertTrue((root/'out/seleccion_agente.json').is_file())


if __name__=='__main__':unittest.main()
