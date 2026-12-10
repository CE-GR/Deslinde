import copy
import unittest
from engine.ai.multimodal_reader import validate_proposal


class ReaderGuardsTests(unittest.TestCase):
    def example(self):
        text='Of 100 patients, 80 responded. H0: response probability = 0.5. The alternative is greater.'
        p={n:{'value':v,'source_id':'s1','quote':text} for n,v in [('successes',80),('trials',100),('null_probability',.5),('alternative','greater')]}
        return p,[{'id':'s1','text':text}]

    def test_valid_and_missing_values(self):
        p,s=self.example();self.assertEqual(validate_proposal(p,s),[])
        p['null_probability']={'value':None,'source_id':None,'quote':''}
        self.assertEqual(validate_proposal(p,s),[])

    def test_invented_sources_quotes_and_visual_only_need_review(self):
        for kind in ('source','quote','visual'):
            p,s=self.example()
            if kind=='source':p['trials']['source_id']='invented'
            if kind=='quote':p['trials']['quote']='We enrolled 90 patients.'
            if kind=='visual':s[0]['text']=''
            self.assertTrue(validate_proposal(p,s))

    def test_invalid_numbers_counts_and_truncated_structures(self):
        for name,value in [('successes',101),('successes',True),('successes',-2),('trials',0),('trials',4.2),('null_probability',1.5),('null_probability',float('nan')),('alternative','one-sided')]:
            p,s=self.example();p[name]['value']=value
            self.assertTrue(validate_proposal(p,s),(name,value))
        p,s=self.example();p.pop('successes');self.assertTrue(validate_proposal(p,s))

    def test_duplicate_sources_and_null_with_citation_fail_closed(self):
        p,s=self.example();self.assertIn('duplicate_source_ids',validate_proposal(p,s+s))
        p['null_probability']['value']=None
        self.assertTrue(validate_proposal(p,s))

    def test_grounding_does_not_claim_semantic_verification(self):
        p,s=self.example();p['successes']['value']=70
        self.assertIn('successes:value_not_in_quote',validate_proposal(p,s))
        # Matching a number is still insufficient to certify its role: 100
        # occurs but actually denotes the denominator, not successes.
        p['successes']['value']=100
        self.assertEqual(validate_proposal(p,s),[])

if __name__=='__main__':unittest.main()
