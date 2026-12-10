"""Controles de evidencia para paneles, proyecciones y cardinalidades."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pandas as pd

from engine.verification.cardinalidad import cardinality_tables, check_cardinalities
from engine.ingesta import EvidenceRegistry, PageRecord, TableArtifact
from engine.verification.mediciones import YES, OPEN, NO
from engine.verification.panel_descriptivo import PANEL, panel_components
from engine.verification.proyeccion_grupos import equations, reproduce, difference, GAP
from engine.verification.recuentos_eventos import FREQUENCIES, record_counts


def page(text, number=1):
    return PageRecord(number, text, text, text.splitlines())


def bundle(pages, table):
    registry = EvidenceRegistry("control", pdf_page_counts={"paper.pdf":len(pages)},
                                line_counts={table.rel_path: 1+len(table.df)})
    return NS(main_pdf=NS(pages=pages,rel_path="paper.pdf"), tables=[table], registry=registry)


class ProjectionTest(unittest.TestCase):
    text = ("If in this expression we substitute the values observed in north samples, the mean, "
            "as found from the values in Table A, is 2.0 - (4.0) (2.0) = -6.0 mm.; "
            "for south, we have 5.0 - (3.0) (2.0) = -1.0 mm.")
    gap = "The difference between the means of the compound measurements was 5.0 mm."
    weights = "Index weights in variable order: 1, -2."

    def setUp(self):
        self.method = page("Table A shows measurements of 3 samples each of the two groups north and south, measured together.")
        self.schema = page("Observed means for two groups and their difference (mm.)\n"
                           "South North Difference\nLength 5.0 2.0 3.0\nWidth 3.0 4.0 -1.0",2)
        self.result = page(self.weights+" "+self.text+" "+self.gap,3)
        # Column order differs from the order of the equation. A third group is out of scope.
        self.table = TableArtifact("data/observations.csv","csv","",1,pd.DataFrame(
            {"width":[2,4,6,1,3,5,25],"group":["north"]*3+["south"]*3+["east"],
             "length":[1,2,3,4,5,6,15]}))
        self.b = bundle([self.method,self.schema,self.result],self.table)

    def calc(self,s=None):
        return reproduce(s or self.text,self.result,self.b,"source")

    def test_reproduce_from_records_then_difference(self):
        proj = self.calc()
        self.assertEqual([p.verdict for p in proj.parts],[YES,YES])
        self.assertEqual(difference(GAP.fullmatch(self.gap),proj,self.result,"source")[0].verdict,YES)
        self.assertEqual(difference(GAP.fullmatch(self.gap.replace("5.0","6.0")),proj,self.result,"source")[0].verdict,NO)
        self.assertEqual(difference(GAP.fullmatch(self.gap.replace("mm","cm")),proj,self.result,"source")[0].verdict,OPEN)
        self.assertTrue(all(self.b.registry.validate_citation(c) for c in proj.parts[0].citations[1:]))

    def test_mutated_value_and_incomplete_group(self):
        self.assertEqual(self.calc(self.text.replace("= -6.0","= -7.0")).parts[0].verdict,NO)
        self.table.df=self.table.df.iloc[1:]
        self.assertEqual(self.calc().parts[0].verdict,OPEN)

    def test_missing_or_ambiguous_definition(self):
        self.method.text=self.method.text.replace("north and south","north and east")
        self.assertEqual(self.calc().parts[0].verdict,OPEN)
        self.assertIsNone(equations(self.text+" The difference was significant."))
        self.assertIsNone(equations(self.text.replace(" = -6.0"," + 10 = -6.0")))

    def test_missing_cell_and_conflicting_rosters(self):
        self.b.tables.append(replace(self.table,rel_path="data/other.csv"))
        self.assertEqual(self.calc().parts[0].verdict,OPEN)
        self.b.tables.pop()
        self.table.df.loc[0,"width"]=float("nan")
        self.assertEqual(self.calc().parts[0].verdict,OPEN)

    def test_uncertain_ocr(self):
        from pathlib import Path
        self.result.ocr_used=True
        self.b.folder=Path(".")
        with patch("engine.verification.proyeccion_grupos.ocr_pdf_page",return_value=self.text.replace(" - (4.0)", " + (4.0)")):
            self.assertEqual(self.calc().parts[0].verdict,OPEN)
        with patch("engine.verification.proyeccion_grupos.ocr_pdf_page",return_value=self.text.replace("mm.","kg.")):
            self.assertEqual(self.calc().parts[0].verdict,OPEN)
        with patch("engine.verification.proyeccion_grupos.ocr_pdf_page",return_value=self.weights+" "+self.text+" "+self.gap):
            self.assertEqual(self.calc().parts[0].verdict,YES)

    def test_weights_need_independent_anchor(self):
        self.result.text=self.result.text.replace("1, -2.", "1, -3.")
        self.assertEqual(self.calc().parts[0].verdict,OPEN)


class PanelTest(unittest.TestCase):
    text = ("We used a 3-amplicon panel, with each amplicon querying an average of "
            "20 base pairs (bp) within one of 2 genes (Table S9).")

    def setUp(self):
        self.table = TableArtifact("data/panel.csv","csv","",1,pd.DataFrame({
            "Amplicon name":["a","b","c"],"Gene":["X","X","Y"],"Region of interest length (bp)":[12,20,29],
            "Amplicon length (bp)":[98,94,97]}))
        self.b=bundle([page(self.text)],self.table)

    def states(self,text=None):
        return [p.verdict for p in panel_components(PANEL.fullmatch(text or self.text),[("Table S9",self.table)],self.b,"source")]

    def test_region_not_total_length(self):
        self.assertEqual(self.states(),[YES,YES,YES])
        self.assertEqual(self.states(self.text.replace("20 base","23 base")),[YES,NO,YES])
        self.assertEqual(self.states(self.text.replace("2 genes","3 genes")),[YES,YES,NO])
        self.table.df=self.table.df.drop(columns=["Region of interest length (bp)"])
        self.assertEqual(self.states(),[OPEN])

    def test_row_missing_duplicate_or_different_claim(self):
        self.table.df.loc[0,"Amplicon name"]="b"
        self.assertEqual(self.states(),[OPEN])
        self.table.df=self.table.df.iloc[1:]
        self.assertEqual(self.states(),[OPEN])
        self.assertIsNone(PANEL.fullmatch(self.text[:-1]+" with high sensitivity."))


class CardinalityTest(unittest.TestCase):
    def setUp(self):
        self.page = page("Table 9\nRepresentation of the simulation variables.\nVariable ID\nInput or output variable\n"
                         "Number of possible values\nA\nWidth\n2\nB\nLoad\n3\n"
                         "Although 5 different designs were simulated, in some cases the output variables of different designs might coincide. "
                         "The full dataset contains 5 observations.")
        self.table = TableArtifact("data/values.csv","csv","",1,
            pd.DataFrame({"A":[1,1,2,2,2],"B":[1.2,1.2,1.22,2.1,3.1]}))
        self.b=bundle([self.page],self.table)

    def run_check(self):
        claim,=cardinality_tables(self.page)
        return check_cardinalities(claim,self.b,"paper")

    def test_precision_and_completeness(self):
        a,b=self.run_check()
        self.assertEqual((a.verdict,b.verdict),(YES,OPEN))
        self.assertIn("4 valores distintos",b.calculation)
        self.assertIn("hay 3",b.calculation)
        self.table.df=self.table.df.iloc[:-1]
        self.assertEqual(self.run_check()[0].verdict,OPEN)

    def test_explicit_distinct_and_mutation(self):
        self.page.raw_text=self.page.raw_text.replace("possible values","distinct observed values")
        self.assertEqual([p.verdict for p in self.run_check()],[YES,NO])
        self.page.raw_text=self.page.raw_text.replace("Load\n3","Load\n4")
        self.assertEqual([p.verdict for p in self.run_check()],[YES,YES])


class EventFrequencyTest(unittest.TestCase):
    text=("We detected at least one mutation in 75%, two mutations in 25%, and more than two mutations "
          "in 25% of the 4 tumors evaluated in our study (Table S5).")

    def setUp(self):
        path="data/results.xlsx"
        self.e=TableArtifact(path,"xlsx","Table S5",1,pd.DataFrame(
            [(p,p+"t","A",v) for p,vs in {"a":["no mutation detected"],"b":["X c.1A>T"],
             "c":["X c.1A>T","Y g.2C>T"],"d":["X c.1A>T","Y g.2C>T","Z c.3T>C"]}.items() for v in vs],
            columns=["patient id","sample id","tumor type","mutation identified in tumor tissue"]),
            title_note="Mutations identified in primary tumors.")
        self.r=TableArtifact(path,"xlsx","Coverage",1,pd.DataFrame(
            [(p,p+"t","A") for p in "abcd"],columns=["patient id","primary tumor sample id","tumor type"]),
            title_note="Clinical characteristics of cancer patients.")
        self.b=bundle([page(self.text)],self.e)
        self.b.tables.append(self.r)

    def states(self,s=None):
        return [p.verdict for p in record_counts(FREQUENCIES.fullmatch(s or self.text),[("Table S5",self.e)],self.b,"source")]

    def test_complete_and_changed(self):
        self.assertEqual(self.states(),[YES,YES,YES])
        self.assertEqual(self.states(self.text.replace("two mutations in 25%", "two mutations in 50%",1)),[YES,NO,YES])
        self.e.df=self.e.df.iloc[1:]
        self.assertIn(OPEN,self.states())

    def test_ids_and_coverage(self):
        self.r.df=self.r.df.iloc[1:]
        self.assertEqual(self.states(),[OPEN])
        self.assertIsNone(FREQUENCIES.fullmatch(self.text[:-1]+" in older patients."))

    def test_aliases_or_duplicate_events(self):
        self.e.df.loc[len(self.e.df)] = ["b","bt","A","X p.Ala, c.1A>T"]
        self.assertEqual(self.states(),[OPEN])
        self.e.df.iloc[-1,-1]="X g.234C>T"
        self.assertEqual(self.states(),[OPEN])
