import unittest
from types import SimpleNamespace

import pandas as pd

from engine.verification.descriptive_statistics import HEADING, audit_caption, captions, paired_model_components
from engine.ingestion import EvidenceRegistry, TableArtifact


class DescriptiveTests(unittest.TestCase):
    def audit(self, text, frame, name="orchard", other=()):
        page = SimpleNamespace(text=text)
        cap, = captions(text)
        tables = [TableArtifact(name+".csv","csv","",1,frame)]
        bundle = SimpleNamespace(registry=EvidenceRegistry("trial"), tables=tables+list(other))
        return audit_caption(bundle,page,cap,"[trial | paper.pdf p.1]")

    def frame(self):
        return pd.DataFrame({"group":["a","a","b","b"],"x":[1,3,0,4],"y":[4,2,6,0]})

    def test_caption_boundaries_and_explicit_link(self):
        text = "Figure 4. In the orchard dataset, 2 groups have x mean = 2.00 and Pearson’s r = -1.00.\nABSTRACT\nThese are separate paragraphs."
        cap, = captions(text)
        self.assertNotIn("ABSTRACT", cap.text)
        parts=self.audit(text,self.frame())
        self.assertEqual([p.verdict for p in parts[:2]],["Verificado"]*2)
        self.assertTrue(all("4 filas" in p.calculation for p in parts[:2]))
        self.assertEqual(len(parts), 2)

    def test_controlled_benchmark_figures(self):
        # Different group sizes and values; independent oracle based on
        # symmetric offsets around each known mean, using exact integers.
        import random
        rng = random.Random(3681)
        for trial in range(60):
            n = rng.randint(2, 6)
            center = rng.randint(-30, 80)
            rows = []
            for i in range(n):
                for _ in range(rng.randint(1, 4)):
                    d = rng.randint(2, 10)
                    rows.extend([(i,center-d,d),(i,center+d,-d)])
            df = pd.DataFrame(rows,columns=["group","x","y"])
            for reported, file, expected in [(center,"orchard","Verificado"),(center+2,"orchard","Contradicho"),(center,"other","No se puede evaluar")]:
                text = f"Figure 3. In the orchard dataset, {n} groups have x mean = {reported}.00."
                parts = self.audit(text, df, name=file)
                self.assertEqual([part.verdict for part in parts],[expected], (trial,text))

    def test_matching_value_does_not_link_another_figure(self):
        text = "Figure 4. Both groups have x mean = 2.00.\n\nThe orchard observations are shown in Figure 3."
        self.assertEqual(self.audit(text,self.frame())[0].verdict,"No se puede evaluar")

    def test_missing_group_missing_values_and_ambiguous_sources(self):
        text = "Figure 4. The orchard data for 2 groups have x mean = 2.00."
        frame=self.frame()
        for bad in [frame.iloc[:2], frame.assign(x=[1,None,0,4])]:
            self.assertEqual(self.audit(text,bad)[0].verdict,"No se puede evaluar")
        duplicate=TableArtifact("other/orchard.csv","csv","",1,frame)
        self.assertEqual(self.audit(text,frame,other=[duplicate])[0].verdict,"No se puede evaluar")

    def test_rounding_and_constant_coordinate(self):
        text="Figure 1. Both orchard groups have x mean = 2.00 and Pearson’s r = -1.00."
        parts=self.audit(text,self.frame().assign(x=[2.009]*4))
        self.assertEqual(parts[0].verdict,"No se puede evaluar")
        self.assertIn("truncamiento: sí",parts[0].calculation)
        self.assertIn("indefinido",parts[1].calculation)

    def test_with_without_must_share_row_and_orientation(self):
        reg=EvidenceRegistry("trial",line_counts={"scores.csv":3})
        df=pd.DataFrame({"model":["a","b"],"auc_without_score":[.51,.61],"auc_with_score":[.65,.71]})
        table=TableArtifact("scores.csv","csv","",1,df)
        def check(a,b): return paired_model_components(f"The AUC was {a} without the score and {b} with the score.",[table],reg,"p.1")
        self.assertEqual(check(".51",".65")[0].verdict,"Verificado")
        self.assertIn("[trial | scores.csv:L2]",check(".51",".65")[0].citations)
        self.assertTrue(all(p.verdict=="No se puede evaluar" for p in check(".51",".71")+check(".65",".51")))

    def test_registering_an_anchor_does_not_prove_its_location(self):
        reg=EvidenceRegistry("trial",pdf_page_counts={"paper.pdf":4},line_counts={"data.csv":3})
        for f,loc in [("ghost.pdf","p.1"),("paper.pdf","p.7"),("data.csv",":L2-L80")]:
            self.assertFalse(reg.validate_citation(reg.register_citation(f,loc,"text")))
