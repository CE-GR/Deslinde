"""Judging boundary tests: new folders, API outages, editorial scope, reporting."""
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import urllib.error

import pandas as pd
from agente_gemini import action_schema
from gemini_cliente import GeminiClient, GeminiError
from deslinde import run_collection_audit
from integridad_editorial import check_local_corrections
from ingesta import EvidenceRegistry, TableArtifact
from recursos_citados import discover_resources
from test_mvp import _make_pdf_text_bytes

SUCCESS={'modelVersion':'test-response-only','usageMetadata':{'promptTokenCount':10,'candidatesTokenCount':3},
         'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'{"ok":true}'}]}}]}


def http_error(code):
    return urllib.error.HTTPError('https://generativelanguage.googleapis.com/',code,'secret-not-to-log',{},io.BytesIO(b'secret-not-to-log'))


def new_paper(root, binomial=False):
    folder=root/'orbital_photometry_new';folder.mkdir()
    (folder/'paper.pdf').write_bytes(_make_pdf_text_bytes('''Independent orbital photometry experiment
Abstract
We observed a median stellar flux of 14.5 units in 31 observations (Table 1).
The telescope detected 19 transient events among 31 observations (61.3%).
Methods
Calibrated fluxes were recorded once per orbit. Raw records were not supplied.
Results
The calibrated stellar flux ranged from 8.2 to 23.7 units across orbital observations.
Data availability
Code: https://github.com/example/orbital-study
Dataset: 10.5281/zenodo.1234567
'''))
    if binomial:
        (folder/'paper.pdf').write_bytes(_make_pdf_text_bytes("""Independent transient detection experiment
Abstract
The telescope detected 19 of 31 transient events (61.3%; P = 0.08).
Methods
We used an exact binomial test for telescope transient events.
The null hypothesis probability was 0.5 and the alternative was two-sided.
Results
The telescope detected 19 of 31 transient events (61.3%; P = 0.08).
"""))
    (folder/'README.md').write_text('Synthetic fixture for execution tests, not a scientific paper. No raw records supplied.')
    return folder


class RetryTests(unittest.TestCase):
    @patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-value'},clear=True)
    def test_transient_retry_then_success_tracks_all_requests(self):
        client=GeminiClient(max_retries=2)
        with patch('gemini_cliente.urllib.request.urlopen',side_effect=[http_error(429),io.BytesIO(json.dumps(SUCCESS).encode())]) as net, patch('gemini_cliente.time.sleep') as sleep:
            self.assertTrue(client.generate('system',{},action_schema())['proposal']['ok'])
        self.assertEqual(net.call_count,2);sleep.assert_called_once()
        self.assertEqual(client.summary()['requests_attempted'],2)
        self.assertEqual(client.summary()['tokens']['prompt'],10)
        self.assertEqual(client.summary()['retry_events'][0]['http_status'],429)

    @patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-value'},clear=True)
    def test_exhausted_quota_is_bounded_and_redacted(self):
        client=GeminiClient(max_retries=2)
        error=http_error(429)
        with patch('gemini_cliente.urllib.request.urlopen',side_effect=error) as net, patch('gemini_cliente.time.sleep'):
            with self.assertRaises(GeminiError) as caught:client.generate('system',{},action_schema())
        self.assertEqual(net.call_count,3)
        self.assertEqual(client.stopped,'http_429')
        self.assertNotIn('secret',str(caught.exception)+json.dumps(client.summary()))
        self.assertTrue(error.fp.closed)

    @patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-value'},clear=True)
    def test_auth_error_and_call_cap_do_not_retry(self):
        for code,limit in ((403,12),(429,1)):
            client=GeminiClient(max_retries=2,max_calls=limit)
            with patch('gemini_cliente.urllib.request.urlopen',side_effect=http_error(code)) as net, patch('gemini_cliente.time.sleep') as sleep:
                with self.assertRaises(GeminiError):client.generate('system',{},action_schema())
            self.assertEqual(net.call_count,1);sleep.assert_not_called()


class NewFolderTests(unittest.TestCase):
    @patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-value'},clear=True)
    def test_mocked_model_can_act_on_new_claim_and_cost_is_attributed(self):
        from test_agente_gemini import action
        raw=json.loads(json.dumps(SUCCESS))
        raw['candidates'][0]['content']['parts'][0]['text']=json.dumps(action('finish',diagnosis='Faltan registros individuales.'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=new_paper(root,binomial=True)
            with patch('gemini_cliente.urllib.request.urlopen',side_effect=lambda *a,**k:io.BytesIO(json.dumps(raw).encode())):
                result,_=run_collection_audit(folder,root/'api',agent_config={'max_claims':1})
            meta=result['meta'];usage=meta['per_paper'][folder.name]
            self.assertEqual(meta['agent_review']['claims'][0]['status'],'finished')
            self.assertEqual(usage['tokens']['prompt'],10)
            self.assertAlmostEqual(usage['estimated_standard_cost_usd'],meta['api_cost_estimate_usd'])
            self.assertIsNone(usage['actual_billed_usd'])
            self.assertNotIn('unit-test-value',(root/'api/agente_gemini'/f'{folder.name}_1.json').read_text())

    @patch.dict(os.environ,{},clear=True)
    def test_new_field_missing_data_key_and_seven_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=new_paper(root)
            with patch('gemini_cliente.urllib.request.urlopen') as net:
                result,paths=run_collection_audit(folder,root/'out',agent_config={})
            net.assert_not_called()
            self.assertEqual(result['meta']['agent_status'],'skipped_missing_key')
            payload=json.loads(paths['collection_json'].read_text())
            r=payload['reviews'][0];self.assertGreater(len(r['claims']),0)
            self.assertLessEqual(len(r['summary_150w'].split()),150)
            for c in r['claims']:self.assertIn(c['rubric_verdict'],{'Verified','Contradicted','Cannot be assessed'})
            md=(root/'out/dossiers'/f"{r['paper_id']}_dossier.md").read_text()
            for i,label in enumerate(['Summary','Main claims','Evidence check','Data and code check','Reporting gaps','Questions for the authors','Recommendation'],1):
                self.assertIn(f'## {i}. {label}',md)
            self.assertIn('10.5281/zenodo.1234567',md)
            telemetry=json.loads((root/'out/telemetria.json').read_text())
            self.assertEqual(telemetry['per_paper'][r['paper_id']]['estimated_standard_cost_usd'],0)
            self.assertGreaterEqual(telemetry['total_seconds_including_reports'],telemetry['elapsed_seconds']-.01)

    @patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-value'},clear=True)
    def test_quota_failure_keeps_new_paper_dossier_and_local_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=new_paper(root,binomial=True)
            baseline,_=run_collection_audit(folder,root/'local')
            with patch('gemini_cliente.urllib.request.urlopen',side_effect=http_error(429)) as net, patch('gemini_cliente.time.sleep'):
                result,paths=run_collection_audit(folder,root/'api',agent_config={'max_claims':2})
            self.assertEqual(net.call_count,3)
            self.assertTrue(paths['html'].is_file())
            self.assertEqual(result['meta']['agent_status'],'fallback_to_local')
            self.assertEqual([c.verdict for c in baseline['reviews'][0].claims],[c.verdict for c in result['reviews'][0].claims])
            self.assertEqual(sum(x['requests_attempted'] for x in result['meta']['per_paper'].values()),3)
            self.assertEqual(result['meta']['agent_review']['claims_attempted'],1)

    def test_resources_are_literal_candidates_not_evidence(self):
        page=NS(page=1,text='Data: phs000001.v1.p1 GSE123456 syn1234567 10.5281/zenodo.1234567 https://github.com/example/repo')
        bundle=NS(paper_id='new',main_pdf=NS(pages=[page]),file_hashes={})
        resources=discover_resources([bundle])['papers'][0]['resources']
        self.assertIn('doi',{r['kind'] for r in resources})
        self.assertTrue(all(not r['used_as_evidence'] and not r['retrieved'] for r in resources))


class EditorialTests(unittest.TestCase):
    def bundle(self,text,tables=(),main=''):
        registry=EvidenceRegistry('new',valid_files={'paper.pdf','supplements/correction.pdf','data/supplementary_table_02.xlsx'},pdf_page_counts={'paper.pdf':1,'supplements/correction.pdf':1})
        return NS(main_pdf=NS(rel_path='paper.pdf',pages=[NS(page=1,text=main)]),
                  supplement_pdfs=[NS(rel_path='supplements/correction.pdf',is_correction=True,pages=[NS(page=1,text=text)])],tables=list(tables),registry=registry)

    def test_local_numeric_correction_match_or_ambiguity_never_verifies_science(self):
        text='In the data for rs999111, the value under Published P Value should read 7.2×10−5.'
        for value,expected in [('7.2×10−5','local_value_matches_correction'),('8.2×10−5','requires_editorial_review'),('7.2×10−5 6.1×10−7','requires_editorial_review')]:
            result=check_local_corrections(self.bundle(text,main='Published P Value rs999111 '+value+' rs222111 1.2×10−4'))
            self.assertEqual(result[0]['status'],expected)
            self.assertFalse(result[0]['changes_claim_verdict'])

    def test_named_sheets_only_and_swapped_values_require_review(self):
        text="In Supplementary Table 2, for the worksheets labelled ‘NewCell’, the column labels were reversed (columns Y and Z in each worksheet)."
        columns=[f'c{i}' for i in range(24)]+['late.pathology.mean','early.pathology.mean','model.FC']
        for values,expected in [([4,2,1],'local_labels_fc_compatible'),([2,4,1],'requires_editorial_review')]:
            t=TableArtifact('data/supplementary_table_02.xlsx','xlsx','NewCell',2,pd.DataFrame([[0]*24+values]*6,columns=columns))
            result=check_local_corrections(self.bundle(text,[t]))
            self.assertEqual(result[0]['status'],expected)
            self.assertEqual(result[0]['rows_compared'],6)
            self.assertFalse(result[0]['changes_claim_verdict'])
        self.assertEqual(check_local_corrections(self.bundle(text,[]))[0]['status'],'requires_editorial_review')

    def test_only_packaged_corrections_are_inspected(self):
        b=self.bundle('External correction https://example.org')
        b.supplement_pdfs=[]
        self.assertEqual(check_local_corrections(b),[])


if __name__=='__main__':unittest.main()
