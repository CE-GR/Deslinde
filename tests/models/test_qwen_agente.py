"""Qwen transport, failure isolation and same deterministic scientific contract."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from engine.ai.agente_gemini import action_schema, run_claim_agent, run_agent_reviews
from engine.ai.gemini_cliente import GeminiError
from engine.ai.qwen_agente import QwenClient, json_schema
from tests.fixtures import fixture, action


def response(proposal, finish='stop'):
    return io.BytesIO(json.dumps({'choices':[{'finish_reason':finish,'message':{'content':json.dumps(proposal)}}],
                                 'usage':{'prompt_tokens':30,'completion_tokens':10}}).encode())


class QwenAgentTests(unittest.TestCase):
    def test_schema_conversion_preserves_nulls_closed_fields_and_original(self):
        original=action_schema()
        converted=json_schema(original)
        self.assertEqual(original['type'],'OBJECT')
        self.assertEqual(converted['type'],'object')
        self.assertFalse(converted['additionalProperties'])
        self.assertEqual(converted['properties']['binomial']['type'],['object','null'])
        self.assertIn(None,converted['properties']['binomial']['properties']['alternative']['properties']['value']['enum'])

    def test_real_transport_shape_loopback_no_keys_and_call_budget(self):
        client=QwenClient(max_calls=1)
        with patch('engine.ai.qwen_agente.urllib.request.urlopen',return_value=response(action('finish'))) as network:
            client.generate('rules',{'claim':'Original unshortened claim'},action_schema())
            request=network.call_args.args[0]
            self.assertEqual(request.full_url,'http://127.0.0.1:18082/v1/chat/completions')
            self.assertNotIn('Authorization',request.headers)
            self.assertEqual(json.loads(request.data)['messages'][1]['role'],'user')
            with self.assertRaises(GeminiError):client.generate('',{},action_schema())
            self.assertEqual(network.call_count,1)
        self.assertEqual(client.tokens,dict(prompt=30,output=10,thinking=0))
        self.assertEqual(client.summary()['actual_billed_usd'],0)

    def test_local_429_stops_without_remote_fallback(self):
        client=QwenClient()
        error=urllib.error.HTTPError('localhost',429,'busy',{},None)
        with patch('engine.ai.qwen_agente.urllib.request.urlopen',side_effect=error) as network:
            for _ in range(2):
                with self.assertRaises(GeminiError):client.generate('',{},action_schema())
            self.assertEqual(network.call_count,1)
        self.assertEqual(client.stopped,'http_429')

    def test_truncated_generation_cannot_dispatch_even_valid_looking_json(self):
        b,c=fixture()
        proposed=action('calculate_range',source_id='T1',groups=['a','b'],claim_quote=c.claim_text)
        with patch('engine.ai.qwen_agente.urllib.request.urlopen',return_value=response(proposed,'length')):
            record=run_claim_agent(b,c,QwenClient(),max_steps=1)
        self.assertEqual(c.verdict,'No se puede evaluar')
        self.assertEqual(record['trace'][0]['error_code'],'incomplete_response')

    def test_qwen_tool_checks_original_alteration_and_missing_data(self):
        for mode,expected in [('original','Verificado'),('altered','Contradicho'),('missing','No se puede evaluar')]:
            b,c=fixture()
            if mode=='altered':c.claim_text=c.claim_text.replace('25 to','35 to')
            if mode=='missing':b.tables[0].df=b.tables[0].df.drop(columns=['test result'])
            proposed=action('calculate_range',source_id='T1',groups=['a','b'],claim_quote=c.claim_text)
            with patch('engine.ai.qwen_agente.urllib.request.urlopen',return_value=response(proposed)):
                record=run_claim_agent(b,c,QwenClient(),max_steps=1)
            self.assertEqual(c.verdict,expected)
            self.assertEqual(record['provider'],'local llama.cpp')
            self.assertTrue(c.agent_audit['trace_file'].startswith('agente_qwen/'))

    def test_qwen_verdict_prose_and_fabricated_citation_cannot_promote(self):
        for proposal in [action('finish',diagnosis='Verified'),action('finish',evidence=[{'source_id':'P999','quote':'made up evidence'}])]:
            b,c=fixture()
            with patch('engine.ai.qwen_agente.urllib.request.urlopen',return_value=response(proposal)):
                run_claim_agent(b,c,QwenClient(),max_steps=1)
            self.assertEqual(c.verdict,'No se puede evaluar')

    def test_local_tokens_are_not_billed_api_tokens_in_full_pipeline(self):
        from tests.fixtures import new_paper
        from engine.revision import run_collection_audit
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);paper=new_paper(folder,binomial=True)
            # A response per call, no external API and no server required for this contract test.
            with patch('engine.ai.qwen_agente.urllib.request.urlopen',side_effect=lambda *a,**k:response(action('finish'))):
                result,_=run_collection_audit(paper,folder/'out',agent_config={'provider':'qwen','max_claims':1})
            meta=result['meta']
            self.assertEqual(meta['api_cost_usd'],0)
            self.assertEqual(meta['agent_review']['requests_attempted'],1)
            self.assertTrue((folder/'out/agente_qwen.json').is_file())
            for usage in meta['per_paper'].values():
                self.assertEqual(sum(usage['tokens'].values()),0)
                self.assertEqual(sum(usage['local_agent_tokens'].values()),40)
                self.assertEqual(usage['actual_billed_usd'],0)


if __name__=='__main__':unittest.main()
