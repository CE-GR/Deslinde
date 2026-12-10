from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from engine.ai.lector_adaptado import AdaptedRetriever, approved_default, load_weights
from engine.ai.pistas_evidencia import add_evidence_leads
from engine.ai.recuperador_evidencia import features, reading_features
from tests.fixtures import retrieval_bundle
from engine.verificador import ClaimAudit


class ReaderTrainingTests(unittest.TestCase):
    def test_feature_compatibility_with_existing_guard(self):
        q='Mortality was 12 percent.'; docs=['Twelve patients were observed.', 'Mortality was 12 percent.']
        a=reading_features(q,docs,[-2,5]);b=features(q,docs,[.2,.9],[-2,5])[:,[0,2,3,4,5]]
        np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):reading_features(q,docs,[1])

    def test_invalid_model_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz'
            for w,schema in [(np.zeros(4),'qasper_reading_v1'),(np.array([1,2,3,4,np.nan]),'qasper_reading_v1'),(np.zeros(5),'other')]:
                np.savez(p,weights=w,feature_schema=np.array(schema))
                with self.assertRaises(ValueError):load_weights(p)

    def test_missing_or_modified_artifacts_cannot_become_default(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.assertFalse(approved_default(root));(root/'crossencoder').mkdir()
            np.savez(root/'lector_qasper.npz',weights=np.ones(5),feature_schema=np.array('qasper_reading_v1'))
            for n in ('model.onnx','tokenizer.json'):(root/'crossencoder'/n).write_bytes(b'fixture')
            files=['lector_qasper.npz','crossencoder/model.onnx','crossencoder/tokenizer.json']
            hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files}
            p=root/'lector_qasper_aprobacion.json';p.write_text(json.dumps({'eligible_as_default':True,'artifact_hashes':hashes}))
            self.assertTrue(approved_default(root))
            (root/'crossencoder/model.onnx').write_bytes(b'changed')
            self.assertFalse(approved_default(root))
            p.write_text('{broken');self.assertFalse(approved_default(root))

    def test_adapted_leads_cannot_change_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d)/'lector_qasper.npz',weights=np.array([0,1,0,0,0]),feature_schema=np.array('qasper_reading_v1'))
            reader=AdaptedRetriever(d,SimpleNamespace(encode=lambda pairs: np.arange(len(pairs),dtype=float)))
            b=retrieval_bundle()
            c=ClaimAudit(1,'A result needing independent measurements.','[trial | paper.pdf p.1]','No se puede evaluar','Missing raw data',['[trial | paper.pdf p.1]'])
            before=asdict(c);rev=SimpleNamespace(paper_id='trial',claims=[c])
            meta=add_evidence_leads([b],[rev],'qasper',retriever=reader)
            after=asdict(c);self.assertTrue(after.pop('evidence_leads'));before.pop('evidence_leads')
            self.assertEqual(before,after);self.assertFalse(meta['changes_verdicts'])
            self.assertEqual(reader.rank('query',[]),[])
            with self.assertRaises(ValueError):reader.rank('query',['text'],0)


if __name__=='__main__':unittest.main()
