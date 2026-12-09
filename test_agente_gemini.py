import io
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error

import pandas as pd
from agente_gemini import LocalTools, action_schema, run_claim_agent
from gemini_cliente import GeminiClient, GeminiError
from ingesta import EvidenceRegistry, TableArtifact
from verificador import ClaimAudit


def action(name, **kwargs):
    return dict(action=name,query="",source_id="",groups=[],claim_quote="",diagnosis="",missing=[],evidence=[],binomial=None,**{}) | kwargs


def fixture():
    t=TableArtifact('observations.csv','csv','',1,pd.DataFrame({
        'patient id':[str(i) for i in range(8)],'tumor type':['A']*4+['B']*4,
        'test result':['positive']+['negative']*3+['positive']*3+['negative']}))
    registry=EvidenceRegistry('synthetic',valid_files={'observations.csv'},line_counts={'observations.csv':9})
    b=SimpleNamespace(paper_id='synthetic',tables=[t],main_pdf=None,supplement_pdfs=[],doc_files={},registry=registry)
    registry.pdf_page_counts["paper.pdf"] = 1
    source = registry.register_citation("paper.pdf", "p.1")
    c=ClaimAudit(1,'The sensitivities (25 to 75%) to detect two cancer types (A and B).',source, 'No se puede evaluar','',[])
    return b,c


class AgentBoundaryTests(unittest.TestCase):
    def test_full_range_computed_and_altered_number_detected(self):
        for altered,expected in [(False,'Verificado'),(True,'Contradicho')]:
            b,c=fixture()
            if altered:c.claim_text=c.claim_text.replace('25 to','35 to')
            result=LocalTools(b).dispatch(action('calculate_range',source_id='T1',groups=['a','b'],claim_quote=c.claim_text),c)
            self.assertEqual(result['status'],'calculated')
            self.assertTrue(result['full_scope_checked'])
            self.assertEqual(c.verdict,expected)

    def test_missing_data_and_extra_scope_do_not_promote(self):
        for mode in ('missing','scope'):
            b,c=fixture()
            if mode=='missing':b.tables[0].df=b.tables[0].df.drop(columns=['test result'])
            else:c.claim_text=c.claim_text[:-1]+' for which there are no screening tests.'
            LocalTools(b).dispatch(action('calculate_range',source_id='T1',groups=['a','b'],claim_quote=c.claim_text),c)
            self.assertEqual(c.verdict,'No se puede evaluar')

    def test_wrong_dataset_or_group_never_promotes(self):
        for sid,groups in [('T999',['a','b']),('T1',['a','c'])]:
            b,c=fixture()
            LocalTools(b).dispatch(action('calculate_range',source_id=sid,groups=groups,claim_quote=c.claim_text),c)
            self.assertEqual(c.verdict,'No se puede evaluar')

    def test_code_and_extra_fields_are_rejected(self):
        b,c=fixture();tools=LocalTools(b)
        for proposal in [action('exec'),action('finish')|{'code':'raise Exception()'}]:
            self.assertEqual(tools.dispatch(proposal,c)['status'],'rejected')

    def test_fabricated_or_unread_quote_rejected(self):
        b,c=fixture();tools=LocalTools(b)
        proposal=action('finish',evidence=[{'source_id':'P999','quote':'fabricated quotation'}])
        self.assertEqual(tools.dispatch(proposal,c)['status'],'rejected')
        tools.search('Rows Columns')
        proposal['evidence'][0]['source_id']='P1'
        self.assertIn('quote_not_found',tools.dispatch(proposal,c)['issues'])

    def test_finish_cannot_assign_a_verdict(self):
        b,c=fixture()
        result=LocalTools(b).dispatch(action('finish',diagnosis='Verified'),c)
        self.assertEqual(result['diagnosis_status'],'model_proposal_not_expert_adjudication')
        self.assertEqual(c.verdict,'No se puede evaluar')

    def test_inspected_table_quote_is_grounded_but_not_verification(self):
        b,c=fixture();tools=LocalTools(b)
        sample=tools.dispatch(action('inspect_table',source_id='T1'),c)
        quote=json.dumps(sample['preview']['data'][0],ensure_ascii=False)
        final=tools.dispatch(action('finish',evidence=[{'source_id':'T1','quote':quote}]),c)
        self.assertEqual(final['status'],'finished')
        self.assertEqual(c.verdict,'No se puede evaluar')
        self.assertEqual(tools.dispatch(action('read_source',source_id='T1'),c)['kind'],'Inspected table sample only')

    def test_loop_receives_tool_observation_then_finishes(self):
        b,c=fixture()
        class Fake:
            model='fake-for-test'
            n=0
            def generate(self,system,context,schema):
                self.n+=1
                if self.n==1:p=action('inspect_table',source_id='T1')
                else:
                    assert context['history'][0]['result']['status']=='sample_only'
                    p=action('finish',diagnosis='Datos inspeccionados; cálculo pendiente.')
                return {'proposal':p}
        result=run_claim_agent(b,c,Fake(),max_steps=2)
        self.assertEqual(result['status'],'finished')
        self.assertEqual(c.verdict,'No se puede evaluar')
        self.assertEqual(result['steps'],2)


class ClientBoundaryTests(unittest.TestCase):
    @patch.dict(os.environ,{},clear=True)
    def test_missing_key_fails_without_network(self):
        with self.assertRaises(GeminiError):GeminiClient()

    @patch.dict(os.environ,{'GEMINI_API_KEY':'test-credential-not-real'},clear=True)
    def test_budget_stops_before_network(self):
        client=GeminiClient(max_estimated_usd=.000001)
        with patch('gemini_cliente.urllib.request.urlopen') as network:
            with self.assertRaises(GeminiError):client.generate('hello',{},action_schema())
            network.assert_not_called()

    @patch.dict(os.environ,{'GEMINI_API_KEY':'test-credential-not-real'},clear=True)
    def test_error_does_not_log_key_or_retry(self):
        client=GeminiClient()
        error=urllib.error.HTTPError('url',429,'test-credential-not-real',{},io.BytesIO(b'test-credential-not-real'))
        with patch('gemini_cliente.urllib.request.urlopen',side_effect=error) as network:
            with self.assertRaises(GeminiError) as caught:client.generate('hello',{},action_schema())
            self.assertNotIn('test-credential',str(caught.exception))
            with self.assertRaises(GeminiError):client.generate('hello',{},action_schema())
            self.assertEqual(network.call_count,1)

    @patch.dict(os.environ,{'GEMINI_API_KEY':'test-credential-not-real'},clear=True)
    def test_usage_includes_thinking_and_artifact_omits_headers(self):
        raw={'modelVersion':'test-version','usageMetadata':{'promptTokenCount':100,'candidatesTokenCount':20,'thoughtsTokenCount':30},
             'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'{"ready":true}','thoughtSignature':'opaque'}]}}]}
        client=GeminiClient()
        with patch('gemini_cliente.urllib.request.urlopen',return_value=io.BytesIO(json.dumps(raw).encode())):
            result=client.generate('hello',{},action_schema())
        self.assertEqual(result['proposal'],{'ready':True})
        self.assertAlmostEqual(client.estimated_cost_usd,.0002)
        self.assertNotIn('test-credential',json.dumps(result))
        self.assertNotIn('thoughtSignature',json.dumps(result))


if __name__=='__main__':unittest.main()
