from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from ingesta import EvidenceRegistry, TableArtifact
from pistas_evidencia import candidate_catalogue, eligible_candidates, add_evidence_leads, compatible_conditions
from recuperador_evidencia import EvidenceRetriever, lexical_scores, features
from verificador import ClaimAudit


class RetrievalTests(unittest.TestCase):
    def bundle(self):
        registry=EvidenceRegistry('trial',valid_files={'paper.pdf','data.csv'},pdf_page_counts={'paper.pdf':2},line_counts={'data.csv':4})
        pdf=SimpleNamespace(rel_path='paper.pdf',is_correction=False,is_supplement=False,pages=[
            SimpleNamespace(page=1,text='The treatment reduced mortality by 25 percent among patients. We compared randomized groups using a prespecified survival analysis.'),
            SimpleNamespace(page=2,text='Mortality was assessed with blinded adjudication and complete follow-up records.')])
        table=TableArtifact('data.csv','csv','',1,pd.DataFrame({'patient_id':['A','B'],'mortality':[0,1]}))
        return SimpleNamespace(paper_id='trial',registry=registry,main_pdf=pdf,supplement_pdfs=[],tables=[table],doc_files={})

    def test_bm25_prefers_specific_measurement(self):
        docs=['Gene expression was assessed in neuronal tissue.', 'Mortality was recorded for all trial patients.']
        ranked=EvidenceRetriever('bm25').rank('Trial patient mortality',docs)
        self.assertEqual(ranked[0]['index'],1)
        self.assertEqual(ranked[0]['status'],'Pista sin verificar')
        self.assertNotIn('verdict',ranked[0])

    def test_claim_cannot_become_its_own_evidence(self):
        b=self.bundle();catalogue=candidate_catalogue(b)
        phrase='The treatment reduced mortality by 25 percent among patients.'
        eligible=eligible_candidates(phrase,catalogue)
        self.assertFalse(any(phrase in c['text'] for c in eligible))
        self.assertTrue(eligible)
        for c in eligible:self.assertTrue(b.registry.validate_citation(c['citation']))

    def test_ocr_like_duplicate_and_normalized_copy_excluded(self):
        query='The treatment reduced mortality by 25 percent among patients.'
        docs=[{'text':'THE treatment reduced mortality by 25 percent among patients!'},
              {'text':'The treatment reduced mortality by 25 per cent among patients.'}]
        self.assertEqual(eligible_candidates(query,docs),[])

    def test_leads_do_not_change_verdict_components_or_supported_citations(self):
        b=self.bundle();claim=ClaimAudit(1,'The treatment reduced mortality by 25 percent among patients.','[trial | paper.pdf p.1]','No se puede evaluar','Missing individual outcomes',['[trial | paper.pdf p.1]'])
        verified=ClaimAudit(2,'A separately verified result','[trial | paper.pdf p.2]','Verificado','calculated',['[trial | paper.pdf p.2]'])
        review=SimpleNamespace(paper_id='trial',claims=[claim,verified]);before=asdict(claim)
        metadata=add_evidence_leads([b],[review],'bm25')
        after=asdict(claim)
        self.assertTrue(after.pop('evidence_leads'));before.pop('evidence_leads')
        self.assertEqual(before,after);self.assertEqual(verified.evidence_leads,[])
        self.assertFalse(metadata['changes_verdicts']);self.assertFalse(metadata['external_evidence_used'])

    def test_schema_preview_never_claims_raw_values_were_reproduced(self):
        items=candidate_catalogue(self.bundle())
        table=next(c for c in items if c['kind'].startswith('Esquema'))
        self.assertIn('no contiene una reproducción',table['kind'])
        self.assertIn('patient_id',table['text'])
        self.assertNotIn('A, B',table['text'])

    def test_main_article_with_correction_link_keeps_article_identity(self):
        b=self.bundle();b.main_pdf.is_correction=True
        candidates=candidate_catalogue(b)
        self.assertTrue(all(c['kind']=='Texto del artículo' for c in candidates if 'paper.pdf' in c['citation']))

    def test_explicit_stratum_mismatch_is_not_a_retrieval_lead(self):
        self.assertFalse(compatible_conditions('Female expression decreased.','Male expression decreased.'))
        self.assertFalse(compatible_conditions('Stage II sensitivity was 73%.','Stage III sensitivity was 73%.'))
        self.assertTrue(compatible_conditions('Stage II sensitivity was 73%.','Stage 2 sensitivity was assessed.'))
        self.assertTrue(compatible_conditions('Female expression decreased.','Male and female expression were compared.'))
        self.assertTrue(compatible_conditions('Female expression decreased.','Expression was normalized.'))
        self.assertEqual(eligible_candidates('Gene expression decreased in women.',[{'text':'Gene expression increased in men at baseline.'}]),[])

    def test_empty_inputs_and_irrelevant_queries_are_finite(self):
        self.assertEqual(EvidenceRetriever('bm25').rank('test',[]),[])
        self.assertTrue(np.isfinite(lexical_scores('', ['','text'])).all())
        self.assertTrue(np.isfinite(features('', [''], [0], [0])).all())
        with self.assertRaises(ValueError):EvidenceRetriever('not-a-model')

    @unittest.skipUnless((Path(__file__).parent/'modelos_evidencia/minilm/model.onnx').exists(),'Optional downloaded models absent')
    def test_downloaded_onnx_models_smoke(self):
        try:import onnxruntime,tokenizers
        except ImportError:self.skipTest('Optional runtime absent')
        from recuperador_evidencia import LocalEncoder
        encoder=LocalEncoder('minilm')
        self.assertEqual(encoder.inference_stats['onnx_batches'],0)
        encoder.encode([])
        self.assertEqual(encoder.inference_stats['onnx_batches'],0)
        emb=encoder.encode(['Patient mortality decreased.','Plant roots grew.'])
        self.assertEqual(emb.shape,(2,384));self.assertTrue(np.isfinite(emb).all())
        self.assertEqual(encoder.inference_stats['sequences_scored'],2)
        self.assertGreater(encoder.inference_stats['input_tokens'],0)
        np.testing.assert_allclose(np.linalg.norm(emb,axis=1),[1,1],atol=1e-5)
        cross=LocalEncoder('crossencoder').encode([('How many patients died?','Patient mortality was 10 percent.')])
        self.assertEqual(cross.shape,(1,));self.assertTrue(np.isfinite(cross).all())

if __name__=='__main__':unittest.main()
