import itertools
import unittest
from types import SimpleNamespace as NS

import pandas as pd

from engine.verification.cohort_descriptives import clinical_statement, cohort_components
from engine.verification.simulated_design import design_components, design_statement, GEOMETRY, AXES
from engine.verification.prose_statistics import normal_tail_statement, normal_tail_components
from engine.ingestion import TableArtifact, EvidenceRegistry, PageRecord
from engine.verification.measurements import diagnostic_sources, YES, NO, OPEN


def make_bundle(tables, page):
    registry=EvidenceRegistry("ensayo",pdf_page_counts={"paper.pdf":1})
    for t in tables:
        registry.valid_files.add(t.rel_path)
        registry.line_counts[t.rel_path]=len(t.df)+1
    return NS(tables=tables,registry=registry,main_pdf=NS(pages=[page],rel_path="paper.pdf"))


def doc(text,raw="",ocr=False):
    return PageRecord(1,text,raw or text,text.splitlines(),ocr)


class ClinicalRosterTest(unittest.TestCase):
    assay="The specificity of TestB was greater than 75%: only 1 of 5 healthy controls scored positive."
    population="We used TestB to study 6 patients who had been diagnosed with stage I to III cancers of the liver or breast."
    mix="The most common stage at presentation was stage II, accounting for 50% of patients, with the remaining patients harboring stage III (17%) or stage I (33%) disease."
    algorithm="We then used this algorithm (supplementary materials) to study the 3 cancer patients with positive TestB tests."

    def setUp(self):
        self.page=doc(self.population)
        frame=pd.DataFrame({"patient id":[f"id{i}" for i in range(11)],
                            "tumor type":["breast","liver"]*3+["healthy"]*5,
                            "AJCC stage":["I","III","I","II","II","II"]+[None]*5,
                            "TestB test result":["positive","negative"]*3+["positive"]+["negative"]*4})
        self.roster=TableArtifact("data/patients.csv","csv","",1,frame,"Clinical characteristics of cancer patients and healthy controls")
        pred=pd.DataFrame({"patient id":["id0","id2","id4"],"Liver probability":[.5,.3,.1],"Breast probability":[.5,.7,.9]})
        self.pred=TableArtifact("data/pred.csv","csv","",1,pred,"TestB localization results")
        self.tables=[self.roster,self.pred]

    def states(self,text):
        b=make_bundle(self.tables,self.page)
        return [p.verdict for p in cohort_components(clinical_statement(text),diagnostic_sources(b),b,"paper")]

    def test_four_calculations_independent_of_expected_values(self):
        self.assertEqual(self.states(self.assay),[YES,YES])
        self.assertEqual(self.states(self.assay.replace("75%","80%")),[YES,NO])
        self.assertEqual(self.states(self.assay.replace("only 1","only 2")),[NO,YES])
        self.assertEqual(self.states(self.population),[YES])
        self.assertEqual(self.states(self.mix),[YES]*4)
        self.assertIn(NO,self.states(self.mix.replace("50%","55%")))
        self.assertEqual(self.states(self.algorithm),[YES])
        self.assertEqual(self.states(self.algorithm.replace("the 3","the 4")),[NO])

    def test_no_approval_for_missing_records_or_population_changes(self):
        self.pred.df.loc[0,"patient id"]="outsider"
        self.assertEqual(self.states(self.algorithm),[OPEN])
        self.roster.df=self.roster.df.iloc[:-1]
        self.assertEqual(self.states(self.assay),[OPEN])
        self.assertEqual(self.states(self.assay.replace("TestB","TestC")),[OPEN])
        self.page.text=self.population.replace("liver or breast","colon or lung")
        self.assertEqual(self.states(self.mix),[OPEN])
        self.assertIsNone(clinical_statement(self.assay[:-1]+" in older women."))

    def test_duplicate_and_conflicting_sources(self):
        duplicate=TableArtifact("data/repeated.csv","csv","",1,self.roster.df.copy(),self.roster.title_note)
        self.tables.append(duplicate)
        self.assertEqual(self.states(self.assay),[YES,YES])
        duplicate.df.loc[6,"TestB test result"]="negative"
        self.assertEqual(self.states(self.assay),[OPEN])

    def test_alternate_wording_and_competing_prediction_roster(self):
        self.assertEqual(self.states("Specificity for TestB is >75%, 1 of 5 healthy controls tested positive."),[YES,YES])
        # Even one good candidate is insufficient if another declared roster disagrees.
        conflicting=TableArtifact("data/alternate.csv","csv","",1,self.pred.df.copy(),self.pred.title_note)
        conflicting.df.loc[0,"patient id"]="missing"
        self.tables.append(conflicting)
        self.assertEqual(self.states(self.algorithm),[OPEN])

    def test_duplicate_patient_ids_are_not_counted(self):
        self.roster.df.loc[4,"patient id"]="id0"
        self.assertEqual(self.states(self.population),[OPEN])


class FactorialDesignTest(unittest.TestCase):
    positive=("Thus, considering two building forms and two glazing area variations with three glazing area "
              "distributions each, for two orientations, we obtained 2 × 2 × 3 × 2 = 24 building samples.")
    total="Therefore, in total we studied 2 × 2 × 3 × 2 + 2 ∗ 2 = 28 buildings."
    zero="In addition, we considered two building forms for the two orientations without glazing."

    def setUp(self):
        fields=("rc","surface","wall","roof","height","area","distribution","orientation")
        layout='\n'.join(f"{col}\n{label}\n9" for col,label in zip(fields,(*GEOMETRY,*AXES)))
        self.page=doc(" ".join([self.positive,self.zero,self.total]),layout)
        rows=[(i,i+2,i+1,i+3,i+4,a,g,o) for i,a,g,o in itertools.product((3,7),(.2,.5),(1,2,3),(3,4))]
        rows += [(i,i+2,i+1,i+3,i+4,0,0,o) for i,o in itertools.product((3,7),(3,4))]
        self.table=TableArtifact("data/design.csv","csv","",1,pd.DataFrame(rows,columns=fields))
        self.bundle=make_bundle([self.table],self.page)

    def states(self,text):
        return [p.verdict for p in design_components(design_statement(text),text,self.page,self.bundle,"paper")]

    def test_independent_grid_and_mutation(self):
        self.assertEqual(self.states(self.positive),[YES])
        self.assertEqual(self.states(self.total),[YES])
        self.assertEqual(self.states(self.positive.replace("= 24","= 25")),[NO])
        self.assertEqual(self.states(self.positive.replace("2 × 3","3 × 2")),[NO])
        self.assertEqual(self.states("Extensive simulations on 28 diverse residential buildings show that X."),[YES,OPEN])
        self.page.text=self.total
        self.assertEqual(self.states(self.total),[OPEN])

    def test_zero_glazing_subset(self):
        self.assertEqual(self.states(self.zero),[YES])
        self.assertEqual(self.states(self.zero.replace("the two orientations","the three orientations")),[NO])
        self.table.df=self.table.df.iloc[:-1]
        self.assertEqual(self.states(self.zero),[OPEN])

    def test_missing_combination_and_duplicate(self):
        self.table.df.iloc[0]=self.table.df.iloc[1]
        self.assertEqual(self.states(self.positive),[OPEN])
        self.table.df=self.table.df.iloc[1:]
        self.assertEqual(self.states(self.positive),[OPEN])

    def test_ambiguous_schema(self):
        self.bundle.tables.append(self.table)
        self.assertEqual(self.states(self.total),[OPEN])


class NormalTailTest(unittest.TestCase):
    clear="For the standard normal distribution, a ratio 3.09023 is exceeded one time in a thousand, and 3.71902 only once in ten thousand trials."
    def states(self,text,page):
        return [p.verdict for p in normal_tail_components(normal_tail_statement(text),page,"page")]
    def test_correct_quantiles_and_wrong_denominator(self):
        self.assertEqual(self.states(self.clear,doc(self.clear)),[YES,YES])
        bad=self.clear.replace("ten thousand","two thousand")
        self.assertEqual(self.states(bad,doc(bad)),[YES,NO])
    def test_incomplete_method_and_ocr_do_not_certify(self):
        ambiguous=self.clear.replace("For the standard normal distribution,","The table of the normal distribution shows that")
        self.assertEqual(self.states(ambiguous,doc(ambiguous)),[OPEN])
        historical=self.clear.replace("3.09023","3-09023")
        self.assertEqual(self.states(historical,doc(historical,ocr=True)),[OPEN,OPEN])

    def test_two_ocr_passes_confirm_printed_historical_numbers_before_comparison(self):
        claim=("The table of the normal distribution (Statistical Methods, Table [1) shows that a ratio "
               "4-89164 is exceeded five times in a million, and 5-32672 only once in two million trials.")
        prefix="The ratio to the standard as estimated is 5-0018. "
        page=doc(prefix+claim,ocr=True)
        alternate=(prefix+"The table of the normal distribution (Statistical Methods, Vable [1) shows that a ratio "
                   "4-89164 is exceeded five times in a million, and 5-32672 only once in two million trials.")
        got=[p.verdict for p in normal_tail_components(normal_tail_statement(claim),page,"page",alternate)]
        self.assertEqual(got,[NO,NO])
        changed=alternate.replace("4-89164","4-41717")
        got=[p.verdict for p in normal_tail_components(normal_tail_statement(claim),page,"page",changed)]
        self.assertEqual(got,[OPEN,OPEN])
