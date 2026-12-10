import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from engine.ingestion import EvidenceRegistry, TableArtifact, read_pdf_artifact
from engine.verification.pathways import pathway_counts, pathway_components
from engine.verification.genomic_absence import absence_components
from engine.verification.measurements import YES, NO, OPEN


class PathwayTests(unittest.TestCase):
    def bundle(self, n=10, a=7, b=5):
        df=pd.DataFrame({'Tumor sample':['S'+str(i) for i in range(n)]})
        groups={}
        for group,gene,k in [('AX','AA1',a),('BX','BB2',b)]:
            df[group+'::'+gene]=['Mut']*k+['']*(n-k)
            df[group+'::All genes']=['Alt']*k+['']*(n-k)
            groups.update({group+'::'+gene:group,group+'::All genes':group})
        t=TableArtifact('paper.pdf','pdf_table','p.3 Table 8 (pathway records)',1,df,
                        title_note=f'Table 8. Mutations of pathways in tumors\nFraction of affected tumors in {n} Discovery Screen samples',column_groups=groups)
        reg=EvidenceRegistry('trial',pdf_page_counts={'paper.pdf':4});reg.valid_files.add('paper.pdf')
        return SimpleNamespace(tables=[t],registry=reg,main_pdf=SimpleNamespace(full_text='')),t

    def audit(self,b,percentages='70%, and 50%',before='AX pathway (AA1), and the BX pathway (BB2). ',suffix=' (Table 8).'):
        text=f'These alterations affected pathways in a majority of tumors ({percentages}, respectively)'+suffix
        b.main_pdf.full_text=before+text
        return pathway_components(text,b,'source',1)

    def test_exact_half_is_not_strict_majority(self):
        b,_=self.bundle();parts=self.audit(b)
        self.assertEqual([p.verdict for p in parts[:3]],[YES,YES,OPEN])
        text=b.main_pdf.full_text[b.main_pdf.full_text.index('These alterations'):].replace('affected pathways','affected each of these pathways')
        b.main_pdf.full_text=b.main_pdf.full_text.replace('affected pathways','affected each of these pathways')
        self.assertEqual(pathway_components(text,b,'source',1)[2].verdict,NO)
        b,_=self.bundle(b=6);parts=self.audit(b,'70%, and 60%')
        self.assertTrue(all(p.verdict==YES for p in parts[:3]))

    def test_seeded_counts_and_wrong_percentages(self):
        rng=random.Random(821)
        for _ in range(40):
            n=rng.randint(6,60);a=rng.randint(0,n);bcount=rng.randint(0,n)
            b,t=self.bundle(n,a,bcount)
            counts=pathway_counts(t)
            self.assertEqual((counts['AX']['affected'],counts['BX']['affected']),(a,bcount))
            good=self.audit(b,f'{100*a/n:.3f}%, and {100*bcount/n:.3f}%')
            self.assertEqual([p.verdict for p in good[:2]],[YES,YES])
            bad=self.audit(b,f'{100*a/n+3:.3f}%, and {100*bcount/n:.3f}%')
            self.assertEqual(bad[0].verdict,NO)

    def test_counts_patients_not_alteration_events(self):
        b,t=self.bundle();t.df['AX::AA2']='';t.df.loc[0,'AX::AA2']='Del';t.column_groups['AX::AA2']='AX'
        c=pathway_counts(t)
        self.assertEqual(c['AX']['affected'],7);self.assertEqual(c['AX']['multiple'],['S0'])

    def test_incomplete_duplicate_unknown_and_inconsistent_data_abstain(self):
        for damage in ('missing_row','duplicate','unknown','aggregate','cohort','blank_id','whitespace_id'):
            b,t=self.bundle()
            if damage=='missing_row':t.df=t.df.iloc[:-1]
            if damage=='duplicate':t.df.loc[1,'Tumor sample']='S0'
            if damage=='unknown':t.df.loc[0,'AX::AA1']='?'
            if damage=='aggregate':t.df.loc[0,'AX::All genes']=''
            if damage=='cohort':t.title_note=t.title_note.replace('10 Discovery','11 Discovery')
            if damage=='blank_id':t.df.loc[0,'Tumor sample']=None
            if damage=='whitespace_id':t.df.loc[0,'Tumor sample']='   '
            self.assertEqual(self.audit(b)[0].verdict,OPEN,damage)

    def test_mapping_uses_names_members_and_reference_not_values(self):
        b,_=self.bundle()
        for before in ('AX pathway (WRONG), and the BX pathway (BB2). ',
                       'AX pathway (AA1). ',
                       'Other pathways showed results. '):
            self.assertEqual(self.audit(b,before=before)[0].verdict,OPEN)
        self.assertEqual(self.audit(b,suffix=' (Table 9).')[0].verdict,OPEN)
        self.assertEqual(self.audit(b,suffix=' (Table 8 and Table 9).')[0].verdict,OPEN)
        b.tables.append(copy.deepcopy(b.tables[0]));self.assertEqual(self.audit(b)[0].verdict,OPEN)

    def test_negation_and_weaker_quantifier_are_not_reinterpreted(self):
        b,_=self.bundle();self.audit(b)
        for text in ['Not these alterations affected pathways in a majority of tumors (70%, and 50%, respectively).',
                     'These alterations affected pathways in at least half of tumors (70%, and 50%, respectively).']:
            self.assertIsNone(pathway_components(text,b,'source',1))

    def test_quantitative_anchor_survives_footer_but_requires_cited_page(self):
        b,_=self.bundle();self.audit(b)
        original=b.main_pdf.full_text
        text=original[original.index('These alterations'):]
        b.main_pdf.full_text=original.replace(' (Table 8).',' Journal footer (Table 8).')
        b.main_pdf.pages=[SimpleNamespace(page=1,text=b.main_pdf.full_text)]
        self.assertEqual(pathway_components(text,b,'source',1)[0].verdict,YES)
        self.assertEqual(pathway_components(text,b,'source',2)[0].verdict,OPEN)
        b.main_pdf.full_text=original+' '+original
        self.assertEqual(pathway_components(text,b,'source',1)[0].verdict,OPEN)

    def test_geometry_from_generated_pdf_and_rejection_of_missing_row(self):
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
        for damage in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'paper.pdf';c=canvas.Canvas(str(p),pagesize=letter)
                c.setFont('Helvetica',9)
                c.drawString(45,720,'Table 8. Mutations of pathways in samples')
                for name,x0,x1 in [('AX',150,310),('BX',330,530)]:
                    c.drawCentredString((x0+x1)/2,694,name+' pathway');c.line(x0,691,x1,691)
                c.drawCentredString(85,676,'Tumor sample')
                for name,x in [('AA1',190),('BB2',390)]:c.drawCentredString(x,676,name)
                for x in (275,490):
                    c.drawCentredString(x,679,'All');c.drawCentredString(x,669,'genes')
                c.line(40,665,560,665)
                for i in range(4):
                    if damage and i==3:continue
                    y=650-i*18;c.drawCentredString(85,y,'S'+str(i))
                    if i<3:c.drawCentredString(190,y,'Mut');c.drawCentredString(275,y,'Alt')
                    if i<2:c.drawCentredString(390,y,'Del');c.drawCentredString(490,y,'Alt')
                c.line(40,582,560,582)
                for value,x in [('0.75',190),('0.75',275),('0.50',390),('0.50',490)]:c.drawCentredString(x,568,value)
                c.line(40,558,560,558)
                c.drawString(40,544,'Mut, mutated; Amp, amplified; Del, deleted; Alt, altered')
                c.drawString(40,531,'Fraction of affected tumors in 4 Discovery Screen samples');c.save()
                _,tables=read_pdf_artifact(p,'paper.pdf',EvidenceRegistry('trial'))
                recovered=[t for t in tables if '(pathway records)' in t.sheet_or_object]
                self.assertEqual(len(recovered),0 if damage else 1)
                if recovered:self.assertEqual(pathway_counts(recovered[0])['BX']['affected'],2)


class NegativeGenomicTests(unittest.TestCase):
    def bundle(self):
        p='data/study.rda';text='None of the other XYZ genes were found to be genetically altered in our analysis.'
        ev=TableArtifact(p,'rda','Events',1,pd.DataFrame({'Gene':['XYZ1@@1','ABC7@@7'],'Type':['Mut','Del'],'Sample':['s1','s2'],'Screen':['Disc','Disc'],'WTNuc':['G',''],'Context':['CpG',''],'MutNuc':['A','']}))
        cv=TableArtifact(p,'rda','Coverage',1,pd.DataFrame({'Gene':['XYZ1@@1','XYZ2@@2','XYZ3A@@3','XYZ2@@2'],'Screen':['Disc','Disc','Disc','Prev'],'NrSamp':[2,2,2,0]}))
        reg=EvidenceRegistry('trial',rda_objects={p:{'Events','Coverage'}});reg.valid_files.add(p)
        return SimpleNamespace(tables=[ev,cv],registry=reg,main_pdf=SimpleNamespace(full_text='XYZ1 is the mutated gene. '+text)),text

    def test_zero_rows_with_coverage_remains_partial(self):
        b,text=self.bundle();parts=absence_components(text,b,'source')
        self.assertEqual([p.verdict for p in parts],[YES,OPEN])
        self.assertIn("'alteration_rows': 0",parts[0].calculation)
        self.assertIn('sin cobertura',parts[0].calculation)

    def test_missing_coverage_different_file_and_unknown_types_abstain(self):
        for damage in ('missing','different_file','type','ambiguous_gene','malformed_id'):
            b,text=self.bundle()
            if damage=='missing':b.tables.pop()
            if damage=='different_file':b.tables[1].rel_path='other.rda'
            if damage=='type':b.tables[0].df.loc[0,'Type']='Unknown'
            if damage=='ambiguous_gene':b.main_pdf.full_text='XYZ2 and '+b.main_pdf.full_text
            if damage=='malformed_id':b.tables[0].df.loc[0,'Gene']='XYZ1@@?'
            self.assertEqual(absence_components(text,b,'source')[0].verdict,OPEN,damage)

    def test_observed_event_is_reported_without_generalizing_subset(self):
        b,text=self.bundle();b.tables[0].df.loc[1,'Gene']='XYZ2@@2'
        parts=absence_components(text,b,'source')
        self.assertIn("'affected_samples': 1",parts[0].calculation)
        self.assertEqual(parts[0].verdict,OPEN)
        self.assertEqual(parts[-1].verdict,OPEN)


if __name__=='__main__':unittest.main()
