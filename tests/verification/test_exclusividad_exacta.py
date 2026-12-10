import copy
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
import random
from types import SimpleNamespace
import unittest

import pandas as pd
from scipy.stats import fisher_exact

from engine.verification.exclusividad_exacta import (ExactBudgetExceeded, analyze_pathways, attach_exact_analyses,
                                exact_distribution, exclusivity_test, global_test, holm)
from engine.ingesta import EvidenceRegistry, TableArtifact
from engine.verificador import ClaimAudit


def brute_distribution(n, margins):
    # Independent oracle: labelled subsets and individual samples, no histograms.
    result = Counter()
    for chosen in product(*(list(combinations(range(n), k)) for k in margins)):
        positives = [set(c) for c in chosen]
        result[sum(sum(i in s for s in positives) == 1 for i in range(n))] += 1
    return dict(result)


class ExactExclusivityTests(unittest.TestCase):
    def fixture(self):
        df = pd.DataFrame({'Tumor sample': ['S1','S2','S3','S4','S5'],
                           'AX::A1':['Mut','Mut','','',''], 'AX::A2':['','','Del','',''],
                           'AX::All genes':['Alt','Alt','Alt','',''],
                           'BX::B1':['Mut','Mut','','',''], 'BX::B2':['Amp','','','Amp',''],
                           'BX::All genes':['Alt','Alt','','Alt','']})
        table = TableArtifact('paper.pdf','pdf_table','p.3 Table 8 (pathway records)',1,df,
            title_note='Table 8. Mutations of pathways\nFraction of affected tumors in 5 Discovery Screen samples',
            column_groups={c:c.split('::')[0] for c in df if '::' in c})
        claim = ClaimAudit(1,'The genes were mutually exclusive (P < 0.05) (Table 8).',
                           '[trial | paper.pdf p.1 (Results)]','No se puede evaluar','Unknown original null',[])
        reg = EvidenceRegistry('trial',pdf_page_counts={'paper.pdf':3});reg.valid_files.add('paper.pdf')
        bundle = SimpleNamespace(main_pdf=SimpleNamespace(full_text=claim.claim_text,
                          pages=[SimpleNamespace(page=1,text=claim.claim_text)]),tables=[table],registry=reg)
        return bundle, SimpleNamespace(claims=[claim]), table

    def test_exact_distribution_against_all_small_labelled_matrices(self):
        # Every 2/3-gene set of margins at N=3, including degenerate columns.
        for m in (2,3):
            for margins in product(range(4), repeat=m):
                got, denominator = exact_distribution(3,margins)
                self.assertEqual(got, brute_distribution(3,margins),margins)
                self.assertEqual(sum(got.values()),denominator)
        # Four genes and unequal margins: aggregation must not lose identities.
        for margins in ((1,1,2,2),(0,1,3,4),(2,2,2,2)):
            self.assertEqual(exact_distribution(4,margins)[0],brute_distribution(4,margins))

    def test_two_genes_match_fisher_exact_at_every_feasible_overlap(self):
        cases = 0
        for n in range(2,13):
            for a in range(n+1):
                for b in range(n+1):
                    distribution, denominator = exact_distribution(n,(a,b))
                    for overlap in range(max(0,a+b-n),min(a,b)+1):
                        t = a+b-2*overlap
                        p = sum(w for s,w in distribution.items() if s>=t)/denominator
                        oracle = fisher_exact([[overlap,a-overlap],[b-overlap,n-a-b+overlap]],alternative='less').pvalue
                        self.assertAlmostEqual(p,oracle,places=13);cases += 1
        self.assertGreater(cases,1000)

    def test_exact_tail_is_superuniform_in_each_enumerated_null(self):
        for margins in product(range(4),repeat=3):
            counts, denominator = exact_distribution(3,margins)
            ps = {t:Fraction(sum(w for s,w in counts.items() if s>=t),denominator) for t in counts}
            for alpha in set(ps.values()):
                rejected = Fraction(sum(counts[t] for t in counts if ps[t]<=alpha),denominator)
                self.assertLessEqual(rejected,alpha)

    def test_row_and_column_permutations_do_not_change_results(self):
        rng=random.Random(4721)
        for _ in range(35):
            rows=[[rng.randrange(2) for _ in range(4)] for _ in range(7)]
            original=exclusivity_test(rows)
            rng.shuffle(rows); order=list(range(4));rng.shuffle(order)
            changed=exclusivity_test([[r[j] for j in order] for r in rows])
            for field in ('p_numerator','p_denominator','exactly_one','null_distribution'):
                self.assertEqual(original[field],changed[field])

    def test_inclusive_ties_and_degenerate_data_have_p_one(self):
        for rows in ([[0,0]]*5, [[1,0]]*5, [[1,1]]*5):
            self.assertEqual(exclusivity_test(rows)['p_value'],1)
        result=exclusivity_test([[1,0],[0,1],[0,0],[0,0]])
        self.assertEqual(Fraction(result['p_numerator'],result['p_denominator']),Fraction(3,4))

    def test_invalid_input_and_resource_limits_fail_closed(self):
        for rows in ([], [[0]], [[1,0],[1]], [[None,0],[1,1]], [[.5,0]], [[1.,0.]], [['1',0]]):
            with self.assertRaises(ValueError):exclusivity_test(rows)
        for n,margins in ((0,[0,0]),(5,[6,1]),(5,[True,1]),(5,[1.0,1]),(5,[-1,2])):
            with self.assertRaises(ValueError):exact_distribution(n,margins)
        for kwargs in ({'max_states':1},{'max_transitions':1}):
            with self.assertRaises(ExactBudgetExceeded):exact_distribution(10,[4,4,4],**kwargs)
        with self.assertRaises(ExactBudgetExceeded):exact_distribution(201,[1,1])

    def test_holm_uses_whole_family_and_is_monotone(self):
        self.assertEqual(holm([Fraction(1,100),Fraction(4,100),Fraction(3,100)]),
                         [Fraction(3,100),Fraction(6,100),Fraction(6,100)])
        self.assertEqual(holm([Fraction(1,100),Fraction(1),Fraction(1)]),
                         [Fraction(3,100),Fraction(1),Fraction(1)])
        self.assertEqual(holm([Fraction(1,50)]*3),[Fraction(3,50)]*3)
        with self.assertRaises(ValueError):holm([Fraction(-1,10)])

    def test_global_convolution_matches_independent_joint_enumeration(self):
        a=exclusivity_test([[1,0],[0,1],[0,0]])
        b=exclusivity_test([[1,1],[0,0],[0,0]])
        da=brute_distribution(3,a['margins']);db=brute_distribution(3,b['margins'])
        tail=sum(wa*wb for ta,wa in da.items() for tb,wb in db.items() if ta+tb>=a['exactly_one']+b['exactly_one'])
        got=global_test([a,b])
        self.assertEqual(Fraction(got['p_numerator'],got['p_denominator']),Fraction(tail,sum(da.values())*sum(db.values())))

    def test_leave_one_out_covers_every_subject_without_cherry_picking(self):
        _,_,table=self.fixture();result=analyze_pathways(table)
        self.assertEqual(len(result['leave_one_out']),5)
        self.assertEqual({r['omitted_sample'] for r in result['leave_one_out']},set(table.df['Tumor sample']))
        for i,row in enumerate(result['leave_one_out']):
            independent=copy.deepcopy(table);independent.df=table.df.drop(i).reset_index(drop=True)
            independent.title_note=independent.title_note.replace('5 Discovery','4 Discovery')
            for original, recalculated in zip(row['pathways'].values(),analyze_pathways_without_recursion(independent)):
                self.assertEqual(original['p_value'],recalculated['p_value'])

    def test_source_binding_does_not_change_verdict_or_components(self):
        bundle,review,_=self.fixture();before=copy.deepcopy(vars(review.claims[0]))
        attach_exact_analyses(bundle,review)
        after=vars(review.claims[0])
        self.assertEqual({k:v for k,v in before.items() if k!='statistical_reanalyses'},
                         {k:v for k,v in after.items() if k!='statistical_reanalyses'})
        result=review.claims[0].statistical_reanalyses[0]
        self.assertFalse(result['changes_verdict']);self.assertEqual(result['status'],'conditional_reanalysis')
        self.assertTrue(all(bundle.registry.validate_citation(c) for c in result['citations']))

    def test_wrong_page_ambiguous_table_duplicate_anchor_and_no_ref_do_not_bind(self):
        for damage in ('page','table','anchor','missing_ref','different_file'):
            bundle,review,table=self.fixture()
            if damage=='page':review.claims[0].source_citation='[trial | paper.pdf p.2]'
            if damage=='table':bundle.tables.append(copy.deepcopy(table))
            if damage=='anchor':bundle.main_pdf.full_text += ' '+bundle.main_pdf.full_text
            if damage=='missing_ref':review.claims[0].claim_text=review.claims[0].claim_text.replace('Table 8','Figure 8')
            if damage=='different_file':table.rel_path='another.pdf'
            attach_exact_analyses(bundle,review)
            self.assertEqual(review.claims[0].statistical_reanalyses,[],damage)

    def test_incomplete_table_or_overlapping_genes_produce_no_p_value(self):
        for damage in ('aggregate','duplicate_id','gene_overlap'):
            bundle,review,table=self.fixture()
            if damage=='aggregate':table.df.loc[0,'AX::All genes']=''
            if damage=='duplicate_id':table.df.loc[1,'Tumor sample']='s1 '
            if damage=='gene_overlap':
                table.df.rename(columns={'BX::B1':'BX::A1'},inplace=True)
                table.column_groups.pop('BX::B1');table.column_groups['BX::A1']='BX'
            attach_exact_analyses(bundle,review)
            result=review.claims[0].statistical_reanalyses[0]
            self.assertEqual(result['status'],'unavailable');self.assertNotIn('pathways',result)
            self.assertEqual(review.claims[0].verdict,'No se puede evaluar')


def analyze_pathways_without_recursion(table):
    return [exclusivity_test(table.df[[c for c in table.df if c.startswith(g+'::') and not c.endswith('All genes')]].ne('').astype(int).values.tolist()) for g in ('AX','BX')]


if __name__=='__main__':unittest.main()
