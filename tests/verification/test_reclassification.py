import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from engine.ingestion import EvidenceRegistry, TableArtifact, read_pdf_artifact
from engine.verification.measurements import YES, OPEN
from engine.verification.reclassification import (FIELDS, reclassification_counts, reclassification_components,
                            reclassification_pdf_table)


class ReclassificationTests(unittest.TestCase):
    labels = ['0 to <3%', '3 to <9%', '≥9%']

    def table(self, event=None, control=None):
        event = np.array(event if event is not None else [[2,3,0],[1,4,2],[0,1,5]])
        control = np.array(control if control is not None else [[9,1,0],[3,8,1],[0,4,4]])
        # Independent oracle: enumerate movements for each individual observation.
        improvements = []
        for sign, matrix in [(1,event),(-1,control)]:
            movements = [sign*((j>i)-(j<i)) for i in range(3) for j in range(3) for _ in range(int(matrix[i,j]))]
            improvements.append(sum(movements)/len(movements))
        nri = 100*sum(improvements)
        rows = []
        for name,matrix in [('event',event),('nonevent',control)]:
            for i in range(3):
                for j in range(3):
                    rows.append(['Model 7: adjusted for age',name,self.labels[i],self.labels[j],int(matrix[i,j]),
                                 int(matrix.sum(axis=1)[i]),int(matrix.sum(axis=0)[j]),int(matrix.sum()),f'{nri:.2f}','0.123'])
        title = ('Table 12. Reclassification of Risk According to the Marker Score\n'
                 'Model without Marker Score Model with Marker Score\n'
                 f'{event.sum()} cases of disease among {event.sum()+control.sum()} person-examinations')
        return TableArtifact('paper.pdf','pdf_table','p.2 Table 12 (reclassification records)',1,
                             pd.DataFrame(rows,columns=FIELDS),title_note=title),nri

    def bundle(self, table):
        reg=EvidenceRegistry('study',pdf_page_counts={'paper.pdf':2},valid_files={'paper.pdf'})
        return SimpleNamespace(tables=[table],registry=reg)

    def test_random_matrices_against_individual_movement_oracle(self):
        rng=random.Random(70531)
        for _ in range(80):
            event=[[rng.randint(0,20) for _ in range(3)] for _ in range(3)]
            control=[[rng.randint(0,40) for _ in range(3)] for _ in range(3)]
            table,expected=self.table(event,control)
            got=reclassification_counts(table)
            self.assertAlmostEqual(got[0]['nri_percent'],expected)
            self.assertEqual(got[0]['event']['n'],sum(map(sum,event)))

    def test_outcome_and_direction_are_not_interchangeable(self):
        e=[[2,3,0],[1,4,2],[0,1,5]];c=[[9,1,0],[3,8,1],[0,4,4]]
        t,x=self.table(e,c);t2,y=self.table(np.array(e).T,np.array(c).T)
        self.assertNotEqual(x,0)
        self.assertAlmostEqual(reclassification_counts(t)[0]['nri_percent'],-reclassification_counts(t2)[0]['nri_percent'])
        t3,z=self.table(c,e);self.assertAlmostEqual(z,-x)

    def test_missing_duplicate_cells_and_groups_abstain(self):
        for damage in ('missing','duplicate','group','category','bad_order','missing_value'):
            t,_=self.table()
            if damage=='missing':t.df=t.df.iloc[:-1]
            if damage=='duplicate':t.df.loc[1]=t.df.loc[0]
            if damage=='group':t.df=t.df[t.df.Outcome=='event']
            if damage=='category':t.df.loc[0,'Old category']='0 to <4%'
            if damage=='bad_order':t.df=t.df.iloc[::-1]
            if damage=='missing_value':t.df.loc[0,'Count']=None
            self.assertIsNone(reclassification_counts(t),damage)

    def test_marginal_totals_are_revalidated(self):
        for column in ('Count','Row total','Column total','Group total'):
            t,_=self.table();t.df.loc[0,column]+=1
            self.assertIsNone(reclassification_counts(t),column)
        t,_=self.table();t.title_note=t.title_note.replace('18 cases','19 cases')
        self.assertIsNone(reclassification_counts(t))

    def test_noninteger_negative_nonfinite_and_weighted_counts_abstain(self):
        for bad in (-1,1.5,'unknown','inf'):
            t,_=self.table();t.df['Count']=t.df['Count'].astype(object);t.df.loc[0,'Count']=bad
            self.assertIsNone(reclassification_counts(t),bad)

    def test_unchanged_categories_and_zero_variance(self):
        t,nri=self.table(np.eye(3,dtype=int)*3,np.eye(3,dtype=int)*5)
        got=reclassification_counts(t)[0]
        self.assertEqual(got['nri_percent'],0)
        self.assertIsNone(got['p_under_uncorrected_normal_approximation'])

    def test_nri_is_not_a_percentage_of_people_correctly_reclassified(self):
        # All events move up AND all non-events down: NRI is 200%, not 100%.
        t,_=self.table([[0,0,8],[0,0,0],[0,0,0]],[[0,0,0],[0,0,0],[8,0,0]])
        self.assertEqual(reclassification_counts(t)[0]['nri_percent'],200)
        parts=reclassification_components('The Marker Score resulted in the appropriate risk reclassification of, at most, 200% of the subjects.',self.bundle(t),'source')
        self.assertEqual([p.verdict for p in parts],[YES,OPEN])

    def test_table_summary_disagreement_does_not_contradict_unrelated_bound(self):
        t,_=self.table();t.df['Reported NRI']='77.00'
        parts=reclassification_components('The Marker Score resulted in the appropriate risk reclassification of, at most, 90% of the subjects.',self.bundle(t),'source')
        self.assertEqual([p.verdict for p in parts],[OPEN,OPEN])

    def test_source_predictor_ambiguity_and_negation(self):
        t,_=self.table();b=self.bundle(t)
        phrase='The Marker Score resulted in the appropriate risk reclassification of, at most, 4% of the subjects.'
        self.assertEqual(reclassification_components(phrase.replace('Marker','Other'),b,'source')[0].verdict,OPEN)
        self.assertIsNone(reclassification_components(phrase.replace('resulted','never resulted'),b,'source'))
        b.tables.append(copy.deepcopy(t));self.assertEqual(reclassification_components(phrase,b,'source')[0].verdict,OPEN)

    def pdf(self, path, damage=None):
        from reportlab.pdfgen import canvas
        import reportlab
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        pdfmetrics.registerFont(TTFont('NriTest', str(Path(reportlab.__file__).parent/'fonts'/'Vera.ttf')))
        t,_=self.table();c=canvas.Canvas(str(path));c.setFont('NriTest',9)
        y=800
        def line(s):
            nonlocal y
            c.drawString(40,y,s);y-=18
        line('Table 12. Reclassification of Risk According to the Marker Score')
        line('Model without Marker Score Model with Marker Score' if damage!='reverse_header'
             else 'Model with Marker Score Model without Marker Score')
        labels=self.labels
        riskline=line
        riskline(' '.join(labels)+' Total at')
        line('Risk Risk Risk Risk');line('number (percent)')
        line('Model 7: adjusted for age')
        for outcome in ('event','nonevent'):
            line('Subjects in whom disease '+('developed' if outcome=='event' else 'did not develop'))
            sub=t.df[t.df.Outcome==outcome]
            for i,label in enumerate(self.labels):
                if damage=='missing_row' and outcome=='event' and i==1:continue
                rows=sub[sub['Old category']==label]
                counts=rows.Count.tolist()+[int(rows['Row total'].iloc[0])]
                if damage=='cell' and outcome=='event' and i==0:counts[0]+=1
                riskline(labels[i]+' risk '+' '.join(map(str,counts)))
            first=sub[sub['Old category']==self.labels[0]]
            totals=first['Column total'].tolist()+[int(first['Group total'].iloc[0])]
            line('Total no. '+' '.join(map(str,totals)))
        line('Net reclassification improvement - % '+str(t.df['Reported NRI'].iloc[0]))
        line('P value 0.123')
        line(t.title_note.splitlines()[-1]);c.save()

    def test_generated_pdf_full_ingestion_and_malformed_rejection(self):
        for damage in (None,'cell','missing_row','reverse_header'):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'paper.pdf';self.pdf(path,damage)
                _,tables=read_pdf_artifact(path,'paper.pdf',EvidenceRegistry('study'))
                got=[t for t in tables if '(reclassification records)' in t.sheet_or_object]
                self.assertEqual(len(got),1 if damage is None else 0,damage)
                if got:self.assertIsNotNone(reclassification_counts(got[0]))


if __name__=='__main__':
    unittest.main()
