from decimal import Decimal
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pandas as pd

from engine.verification.cardinalidad import Cardinalities, repeated_outputs
from engine.verification.published_distributions import caption_profiles, profile_parts, stage_summary, STAGE_SUMMARY
from engine.ingestion import EvidenceRegistry, PageRecord, TableArtifact
from engine.verification.measurements import YES, NO, OPEN, Component
from engine.verification.group_projection import Projection, dispersion_components, df_passages


def table(name,frame):
    return TableArtifact("data/"+name,"csv","",1,pd.DataFrame(frame))


def bundle(text,tables,doc=""):
    page=PageRecord(1,text,text,text.splitlines())
    reg=EvidenceRegistry("replica",pdf_page_counts={"paper.pdf":1},
                         line_counts={t.rel_path:len(t.df)+1 for t in tables}|{"README.md":1})
    return NS(main_pdf=NS(pages=[page],rel_path="paper.pdf"),tables=tables,registry=reg,readme_text=doc)


class CohortDistributionTests(unittest.TestCase):
    caption=("Figure 8. Example. Panel C shows the 5-year cumulative incidence of type 2 diabetes grouped according "
             "to whether the genotype score was low (≤8, 1 cases of diabetes among 3 participants at risk), "
             "medium (9 to 14, 2 cases among 5 at risk), or high (≥15, 1 cases among 2 at risk). "
             "Overall, among the 10 participants at risk, 30% had a low genotype score, 50% had a medium score, "
             "and 20% had a high score.")
    def setUp(self):
        self.t=table("figure_8c_incidence.csv",{"genotype_score_min":[15,3,9],"genotype_score_max":[20,8,14],
                                               "participants_at_risk":[2,3,5]})
        self.b=bundle(self.caption,[self.t],"The counts are from Figure 8C.")

    def check(self,text=None):
        self.b.main_pdf.pages[0].text=text or self.caption
        profile,=caption_profiles(self.b.main_pdf.pages[0])
        return [c.verdict for c in profile_parts(profile,self.b,"src")]

    def test_counts_and_mutation(self):
        self.assertEqual(self.check(),[YES]*3)
        self.assertEqual(self.check(self.caption.replace("50%","55%")),[YES,NO,YES])

    def test_denominator_and_boundaries(self):
        self.assertEqual(self.check(self.caption.replace("the 10 participants","the 9 participants")),[OPEN])
        self.t.df.loc[0,"genotype_score_min"]=14
        self.assertEqual(self.check(),[OPEN])

    def test_missing_scope(self):
        self.b.readme_text="Different panel Figure 8B."
        self.assertEqual(self.check(),[OPEN])


class StageSummaryTests(unittest.TestCase):
    def setUp(self):
        self.claim=STAGE_SUMMARY.fullmatch("The number of samples per stage for each of the two tumor types is summarized in table S4.")
        self.total=table("summary.csv",{"Tumor Type":["Lung",None,None,"Liver",None,None],
            "AJCC Stage":["I","II","I-II"]*2,"Patients (n)":[2,0,2,1,1,2]})
        self.raw=table("roster.csv",{"AJCC Stage":["I","I","I","II"]})
        self.raw.title_note="Clinical characteristics of cancer patients"
        ids=(("a","lung","I",0),("b","lung","I",1),("c","liver","I",0),("d","liver","II",1))
        self.src=NS(table=self.raw,stage_identity=("test",ids))
        self.b=bundle(self.claim[0],[self.total,self.raw])

    def check(self):
        return [c.verdict for c in stage_summary(self.claim,[self.src],[("Table S4",self.total)],self.b,"src")]

    def test_includes_zero_strata_and_detects_transposed_counts(self):
        self.assertEqual(self.check(),[YES,YES])
        self.total.df.loc[[0,1],"Patients (n)"]=[0,2]
        self.assertEqual(self.check(),[YES,NO])

    def test_missing_row_or_duplicate_patient(self):
        self.total.df=self.total.df.iloc[1:]
        self.assertEqual(self.check(),[OPEN])
        self.setUp()
        self.src.stage_identity=("test",self.src.stage_identity[1][:-1])
        self.assertEqual(self.check(),[OPEN])


class OutputTupleTests(unittest.TestCase):
    def setUp(self):
        spec=("Following the classical mathematical convention, we use X to denote input variables and y to denote "
              "output variables. The full dataset contains 4 observations.")
        self.t=table("design.csv",{"x1":[2,3,5,9],"Y1":[2,2,4,5],"Y2":[7,7,4,7]})
        self.b=bundle(spec,[self.t])
        self.c=Cardinalities(1,"Table 9","Description.",[("X1","Depth",4),("y1","Rate",3),("y2","Load",2)],4,True)

    def check(self):
        return repeated_outputs(self.c,self.b,"src")[0].verdict

    def test_joint_output_matches_not_marginals(self):
        self.assertEqual(self.check(),YES)
        self.t.df.loc[1,"Y2"]=4
        self.c.output_statement="Outputs coincide."
        self.assertEqual(self.check(),NO)
        self.c.output_statement="Outputs might coincide."
        self.assertEqual(self.check(),OPEN)

    def test_duplicated_inputs_and_missing_measurements(self):
        self.t.df.loc[0,"x1"]=3
        self.assertEqual(self.check(),OPEN)
        self.t.df.loc[0,["x1","Y1"]]=[2,None]
        self.assertEqual(self.check(),OPEN)


class DispersionTests(unittest.TestCase):
    df="Since ten specimens of each group were used these sums contain 18 degrees of freedom"
    se="For means of ten the same average difference has the standard error 1.0 mm., or only about one-tenth of its value."
    scope=("The sums of squares and products of deviations from the group means are shown in Table IV. ")
    method=("The difference between the means of the compound measurements was 10 mm. "
            "The average variance of the two groups in respect of the compound measurements may be estimated by "
            "dividing this value (85) by 17; the variance of the difference between two means of ten specimens each, "
            "by dividing again by 5. ")
    def setUp(self):
        self.pr=Projection([Component("Group",YES,"summed",["group"])],[Decimal(12),Decimal(2)],
                           "", "mm",10,Decimal(85),1,2)
        self.b=bundle(self.scope+self.df+". "+self.method+self.se,[])
        self.page=self.b.main_pdf.pages[0]

    def test_observed_standard_error_and_changed_magnitude(self):
        self.assertEqual([c.verdict for c in dispersion_components(self.se,self.pr,self.page,self.b,"src")],[YES,YES])
        wrong=self.se.replace("1.0 mm","2.0 mm")
        self.page.text=self.method+wrong
        self.assertEqual(dispersion_components(wrong,self.pr,self.page,self.b,"src")[0].verdict,NO)

    def test_unstated_or_inconsistent_method(self):
        self.page.text=self.page.text.replace("by 17","by 18")
        self.assertEqual(dispersion_components(self.se,self.pr,self.page,self.b,"src")[0].verdict,OPEN)
        self.assertEqual(dispersion_components(self.se,None,self.page,self.b,"src")[0].verdict,OPEN)

    def test_degrees_of_freedom(self):
        claim,=df_passages(self.page)
        self.assertEqual(dispersion_components(claim[0],self.pr,self.page,self.b,"src")[0].verdict,YES)
        self.assertEqual(dispersion_components(self.df.replace("18","19"),self.pr,self.page,self.b,"src")[0].verdict,NO)
