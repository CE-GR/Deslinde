import copy
import random
from types import SimpleNamespace
import unittest

import pandas as pd

from engine.verification.variant_cohorts import variant_partition,variant_cohort_components
from engine.verification.uncertain_controls import specificity_scenarios,uncertain_control_components
from engine.ingestion import TableArtifact,EvidenceRegistry
from engine.verification.measurements import diagnostic_sources,YES,OPEN


class CohortVariantTests(unittest.TestCase):
    def bundle(self):
        p=TableArtifact('paper.pdf','pdf_table','p.3 (patient records)',1,
            pd.DataFrame({'Patient ID':['A1','a2','B1','B2','B3'],'Amino acid':['P77H','P77H','P77H','P77H','P77S']}),
            title_note='Table 4. Characteristics of patients with XYZ1 mutations')
        c=TableArtifact('paper.pdf','pdf_table','p.2 (pathway records)',1,
            pd.DataFrame({'Tumor sample':['a1','A2','A3'],'AX::AA1':['Mut','',''],'AX::All genes':['Alt','','']}),
            title_note='Table 3. Mutations in pathways. Fraction of affected tumors in 3 Discovery Screen samples',
            column_groups={'AX::AA1':'AX','AX::All genes':'AX'})
        phrase='Two GBMs evaluated in our Prevalence Screen were found to have heterozygous somatic P77H mutations and an additional one tumors had a third distinct somatic mutation affecting the same amino acid residue, P77S (fig.'
        reg=EvidenceRegistry('trial',valid_files={'paper.pdf'},pdf_page_counts={'paper.pdf':3})
        b=SimpleNamespace(tables=[p,c],registry=reg,main_pdf=SimpleNamespace(full_text='The gene XYZ1 was evaluated. '+phrase))
        return b,p,c,phrase

    def test_partition_matches_ids_not_row_order_and_normalizes_case(self):
        b,p,c,text=self.bundle();result=variant_partition(p,c)
        self.assertEqual(result['inside_counts'],{'P77H':2});self.assertEqual(result['outside_counts'],{'P77H':2,'P77S':1})
        p.df=p.df.sample(frac=1,random_state=41);c.df=c.df.sample(frac=1,random_state=4)
        self.assertEqual(variant_partition(p,c)['outside_counts'],result['outside_counts'])

    def test_counts_are_partial_not_zygosity_or_screen_confirmation(self):
        b,_,_,text=self.bundle();parts=variant_cohort_components(text,b,'source')
        self.assertEqual([p.verdict for p in parts],[YES,YES,OPEN])
        self.assertIn('heterocigosis',parts[-1].measurement)
        self.assertIn('no se deduce',parts[0].calculation)

    def test_corrupt_ids_variants_or_incomplete_cohort_abstain(self):
        for mode in ('duplicate','blank','unknown_variant','missing_cohort_row','wrong_file','bad_aggregate'):
            b,p,c,text=self.bundle()
            if mode=='duplicate':p.df.loc[2,'Patient ID']='a1'
            if mode=='blank':p.df.loc[0,'Patient ID']=' '
            if mode=='unknown_variant':p.df.loc[0,'Amino acid']='unknown'
            if mode=='missing_cohort_row':c.df=c.df.iloc[:-1]
            if mode=='wrong_file':c.rel_path='other.pdf'
            if mode=='bad_aggregate':c.df.loc[0,'AX::All genes']=''
            self.assertIsNone(variant_partition(p,c),mode)
            self.assertEqual(variant_cohort_components(text,b,'source')[0].verdict,OPEN)

    def test_wrong_gene_duplicate_table_unanchored_and_negation(self):
        b,p,c,text=self.bundle();b.main_pdf.full_text=text
        self.assertEqual(variant_cohort_components(text,b,'source')[0].verdict,OPEN)
        b,p,c,text=self.bundle();b.tables.append(copy.deepcopy(p))
        self.assertEqual(variant_cohort_components(text,b,'source')[0].verdict,OPEN)
        b,p,c,text=self.bundle();b.main_pdf.full_text+=' '+text
        self.assertEqual(variant_cohort_components(text,b,'source')[0].verdict,OPEN)
        self.assertIsNone(variant_cohort_components('Not '+text,b,'source'))

    def test_bad_expected_count_does_not_prove_biological_contradiction(self):
        b,p,c,text=self.bundle();text=text.replace('Two GBMs','Nine GBMs');b.main_pdf.full_text='XYZ1 '+text
        self.assertEqual([p.verdict for p in variant_cohort_components(text,b,'source')],[OPEN,YES,OPEN])


class UncertainControlTests(unittest.TestCase):
    phrase='We could not be certain that the few false positive–testing individuals identified among the healthy cohort did not actually have an as-yet undetected cancer, but classifying them as false positives provided the most conservative approach to classification and interpretation of the data.'

    def bundle(self):
        t=TableArtifact('records.csv','csv','',1,pd.DataFrame({'patient id':['p1','p2','p3','p4','p5'],
            'tumor type':['healthy']*4+['breast'],'test result':['negative','negative','positive','positive','positive'],
            'stage':['NA']*4+['II']}))
        r=EvidenceRegistry('trial',valid_files={'records.csv'},line_counts={'records.csv':6})
        b=SimpleNamespace(tables=[t],registry=r,main_pdf=None)
        return b,t

    def test_random_scenarios_against_explicit_individual_reclassification(self):
        rng=random.Random(725)
        for _ in range(60):
            tn=rng.randint(1,100);fp=rng.randint(0,20)
            cases=specificity_scenarios(tn,tn+fp)
            for k,row in enumerate(cases):
                truth=['control']*tn+['cancer']*k+['control']*(fp-k)
                test=['negative']*tn+['positive']*fp
                controls=[prediction for status,prediction in zip(truth,test) if status=='control']
                self.assertEqual(row['specificity'],controls.count('negative')/len(controls))
            self.assertEqual(cases[0]['specificity'],min(x['specificity'] for x in cases))

    def test_unknown_outcomes_never_become_verified_diagnoses(self):
        b,t=self.bundle();parts=uncertain_control_components(self.phrase,diagnostic_sources(b),b.registry,'source')
        self.assertEqual([p.verdict for p in parts],[YES,OPEN]);self.assertIn('seguimiento',parts[1].calculation)

    def test_ambiguous_source_duplicate_id_and_unrecognized_result(self):
        for damage in ('duplicate','result','different_source'):
            b,t=self.bundle()
            if damage=='duplicate':t.df.loc[1,'patient id']='p1'
            if damage=='result':t.df.loc[1,'test result']='unknown'
            if damage=='different_source':
                other=copy.deepcopy(t);other.df.loc[0,'test result']='positive';b.tables.append(other)
            parts=uncertain_control_components(self.phrase,diagnostic_sources(b),b.registry,'source')
            self.assertEqual([p.verdict for p in parts],[OPEN])

    def test_invalid_denominators_and_different_claims(self):
        for tn,total in [(0,5),(5,4),(-1,4),(1.5,4),(True,4)]:self.assertIsNone(specificity_scenarios(tn,total))
        b,_=self.bundle()
        self.assertIsNone(uncertain_control_components('The positive patients had cancer.',diagnostic_sources(b),b.registry,'source'))

if __name__=='__main__':unittest.main()
