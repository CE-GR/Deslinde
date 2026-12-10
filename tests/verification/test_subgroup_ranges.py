import copy
import unittest
from types import SimpleNamespace
import pandas as pd

from engine.ingestion import TableArtifact, EvidenceRegistry
from engine.verification.measurements import diagnostic_sources,YES,NO,OPEN
from engine.verification.subgroup_ranges import prepare_range,proposal_options,execute_range


class NamedGroupRangeTests(unittest.TestCase):
    text='The sensitivities (25 to 75%) to detect two cancer types (A and B).'

    def bundle(self):
        t=TableArtifact('observations.csv','csv','',1,pd.DataFrame({
            'patient id':[str(i) for i in range(8)],'tumor type':['A']*4+['B']*4,
            'test result':['positive']+['negative']*3+['positive']*3+['negative']}))
        b=SimpleNamespace(tables=[t],main_pdf=None,registry=EvidenceRegistry('test',valid_files={'observations.csv'},line_counts={'observations.csv':9}))
        return b,t

    def test_reproduces_range_and_preserves_unchecked_clinical_scope(self):
        b,_=self.bundle();s=diagnostic_sources(b)
        parts=execute_range(self.text,s,'source')
        self.assertEqual([p.verdict for p in parts],[YES,YES])
        self.assertIn('a: 1/4',parts[0].calculation)
        other=self.text[:-1]+' for which there are no screening tests.'
        self.assertEqual([p.verdict for p in execute_range(other,s,'source')],[YES,YES,OPEN])

    def test_altered_bound_and_swapped_group_labels_are_not_accepted(self):
        b,_=self.bundle();s=diagnostic_sources(b)
        self.assertEqual(execute_range(self.text.replace('25 to','35 to'),s,'source')[0].verdict,NO)
        self.assertEqual(execute_range(self.text.replace('75%','65%'),s,'source')[1].verdict,NO)
        self.assertEqual(execute_range(self.text.replace('(A and B)','(A and C)'),s,'source')[0].verdict,OPEN)

    def test_missing_required_data_never_becomes_zero_or_partial_denominator(self):
        for mode in ['column','value','id','group','duplicate']:
            b,t=self.bundle()
            if mode=='column':t.df=t.df.drop(columns=['test result'])
            if mode=='value':t.df.loc[0,'test result']=None
            if mode=='id':t.df.loc[0,'patient id']=None
            if mode=='group':t.df=t.df[t.df['tumor type']!='B']
            if mode=='duplicate':t.df.loc[0,'patient id']='1'
            self.assertEqual(execute_range(self.text,diagnostic_sources(b),'source')[0].verdict,OPEN,mode)

    def test_same_numbers_do_not_override_population_and_negation(self):
        b,_=self.bundle();s=diagnostic_sources(b)
        for text in [self.text+' In women.',self.text+' In stage II.',self.text.replace('The sensitivities','The adjusted sensitivities'),
                     self.text.replace('The sensitivities','We did not observe sensitivities'),self.text.replace('two cancer','three cancer'),self.text.replace('(A and B)','(A and A)')]:
            self.assertEqual(execute_range(text,s,'source')[0].verdict,OPEN,text)

    def test_conflicting_sources_need_explicit_reference(self):
        b,t=self.bundle();other=copy.deepcopy(t);other.rel_path='other.csv';other.df.loc[0,'test result']='negative';b.tables.append(other)
        s=diagnostic_sources(b)
        self.assertEqual(execute_range(self.text,s,'source')[0].verdict,OPEN)
        parts=execute_range(self.text,s,'source',cited_tables=[('obs',t)],explicit_refs=True)
        self.assertEqual([p.verdict for p in parts],[YES,YES])

    def test_model_cannot_change_dataset_groups_operation_or_add_code(self):
        b,_=self.bundle();s=diagnostic_sources(b);plan=prepare_range(self.text,s,'source');good=proposal_options(plan)
        self.assertEqual([p.verdict for p in execute_range(self.text,s,'source',proposal=good)],[YES,YES])
        bads=[good|{'source_id':'other.csv#'},good|{'operation':'eval'},good|{'groups':['a']},good|{'code':'print(1)'},good|{'claim_quote':'fabricated'}]
        for bad in bads:self.assertEqual(execute_range(self.text,s,'source',proposal=bad)[0].verdict,OPEN)

    def test_named_assay_is_bound_to_the_result_column(self):
        b,t=self.bundle();text=self.text.replace('sensitivities','sensitivities of AssayX')
        self.assertEqual(execute_range(text,diagnostic_sources(b),'source')[0].verdict,OPEN)
        t.df=t.df.rename(columns={'test result':'AssayX Test Result'})
        self.assertEqual([p.verdict for p in execute_range(text,diagnostic_sources(b),'source')],[YES,YES])

    def test_group_order_and_longer_literal_quote_do_not_change_scope(self):
        b,_=self.bundle();s=diagnostic_sources(b);plan=prepare_range(self.text,s,'source')
        proposal=proposal_options(plan);proposal['groups']=list(reversed(proposal['groups']));proposal['claim_quote']=self.text
        self.assertEqual([p.verdict for p in execute_range(self.text,s,'source',proposal=proposal)],[YES,YES])

    def test_changed_rows_invalidate_previous_plan(self):
        b,t=self.bundle();plan=prepare_range(self.text,diagnostic_sources(b),'source')
        t.df.loc[0,'test result']='negative'
        result=execute_range(self.text,diagnostic_sources(b),'source',proposal=proposal_options(plan),expected_identity=plan['data_identity_sha256'])
        self.assertEqual(result[0].verdict,OPEN);self.assertIn('cambiaron',result[0].calculation)


if __name__=='__main__':unittest.main()
