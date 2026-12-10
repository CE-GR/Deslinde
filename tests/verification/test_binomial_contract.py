import unittest
from engine.verification.binomial_contract import review_spec


def proposal(text,k,n,p,a):
    return {key:{'value':value,'source_id':'s1' if value is not None else None,'quote':text if value is not None else ''}
            for key,value in zip(('successes','trials','null_probability','alternative'),(k,n,p,a))}

class TypedContractTests(unittest.TestCase):
    def check(self,text,values,claim='The patient response probability differed.'):
        return review_spec(claim,proposal(text,*values),[{'id':'s1','text':text}])

    def test_explicit_positive_controls_and_percent_null(self):
        for k,n,p in [(17,31,.35),(4,19,.20),(0,12,.70)]:
            text=f'Of {n} patients, {k} responded. The null probability was {p*100:g}%. We used alternative greater.'
            self.assertTrue(self.check(text,[k,n,p,'greater'])['admissible_for_review'])

    def test_percent_is_not_count_and_one_sided_is_not_direction(self):
        text='The median sensitivity was 72% (one-sided binomial test).'
        result=self.check(text,[72,None,None,'greater'])
        self.assertIn('successes:no_explicit_integer_count',result['issues'])
        self.assertIn('alternative:direction_not_explicit',result['issues'])
        self.assertFalse(result['admissible_for_review'])

    def test_observed_probability_does_not_supply_null(self):
        text='Of 90 patients, 36 responded. The observed response probability was 0.4. We used alternative greater.'
        self.assertIn('null_probability:no_explicit_null_statement',self.check(text,[36,90,.4,'greater'])['issues'])

    def test_explicit_population_switch_is_rejected(self):
        text='Of 40 controls, 10 responded. The null probability was 0.2. We used alternative greater.'
        result=self.check(text,[10,40,.2,'greater'])
        self.assertFalse(result['admissible_for_review'])
        self.assertIn('null_probability:different_population',result['issues'])
        self.assertTrue(self.check(text,[10,40,.2,'greater'],'The controls had a response.')['admissible_for_review'])

if __name__=='__main__':unittest.main()
