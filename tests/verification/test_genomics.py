import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from engine.verification.genomics import CELL_NAMES, gene_sets, gene_components, correlation_components, recognizes_gene_claim, cited_figure_context
from engine.ingestion import TableArtifact, EvidenceRegistry, column_group_labels, read_pdf_artifact
from engine.verification.measurements import YES, NO, OPEN
from engine.verification.patients import patient_components, km_from_table


class GenomicEvidenceTests(unittest.TestCase):
    def bundle(self, seed=7, contrast='pathology'):
        rng=random.Random(seed)
        path='data/results.xlsx'
        legend=TableArtifact(path,'xlsx','Summary_table',2,pd.DataFrame({
            'Table tabs':list(CELL_NAMES),'Explanation':['differential expression analysis for '+v+'.' for v in CELL_NAMES.values()]}),excel_range='A2:B8')
        tabs=[legend]; truth={}
        group='no-pathology vs '+contrast+' differential expression'
        if contrast=='early':group='no-pathology vs early-pathology differential expression'
        for cell in CELL_NAMES:
            genes=['G'+str(i) for i in range(40)]
            flags=[rng.random()<.35 for _ in genes]
            flags[0]=True
            effects=[rng.choice([-1.,1.]) for _ in genes]
            df=pd.DataFrame({'gene':genes,'IndModel.FC':effects,'DEGs.Ind.Model':[True]*40,'DEGs.Ind.Mix.models':flags})
            tabs.append(TableArtifact(path,'xlsx',cell,2,df,excel_range='A2:D42',column_groups={c:group for c in df}))
            truth[cell]={g for g,f in zip(genes,flags) if f}
        registry=EvidenceRegistry('synthetic',sheet_names={path:set(['Summary_table',*CELL_NAMES])},pdf_page_counts={'paper.pdf':1})
        registry.valid_files.update([path,'paper.pdf'])
        return SimpleNamespace(tables=tabs,registry=registry),truth

    def count(self,n):
        return f'We compared levels of gene expression in cells isolated from AD-pathology versus no-pathology individuals by cell type (Methods), and identified {n:,} unique differentially expressed genes (DEGs) that implicated all major cell types (Fig. 1a, b, Supplementary Table 2).'

    def audit(self,text,b,context=''):
        return gene_components(text,gene_sets(b),'[synthetic | paper.pdf p.1]',context)

    def test_seeded_union_and_false_count(self):
        for seed in range(30):
            b,truth=self.bundle(seed)
            n=len(set.union(*truth.values()))
            good=self.audit(self.count(n),b)
            self.assertTrue(all(c.verdict==YES for c in good),(seed,good))
            self.assertEqual(self.audit(self.count(n+4),b)[0].verdict,NO)

    def test_selection_uses_combined_model_not_independent_flag(self):
        b,truth=self.bundle()
        sources=gene_sets(b)
        self.assertEqual({s.cell:set(s.genes) for s in sources},truth)
        self.assertLess(len(sources[0].genes),40)

    def test_missing_metadata_duplicate_and_invalid_records_abstain(self):
        for failure in ['legend','group','duplicate','missing','unknown_flag','missing_cell']:
            b,_=self.bundle();t=b.tables[1]
            if failure=='legend':b.tables=b.tables[1:]
            elif failure=='group':t.column_groups={}
            elif failure=='duplicate':t.df.loc[1,'gene']=t.df.loc[0,'gene']
            elif failure=='missing':t.df.loc[0,'IndModel.FC']=float('nan')
            elif failure=='unknown_flag':t.df['DEGs.Ind.Mix.models']=t.df['DEGs.Ind.Mix.models'].astype(object);t.df.loc[0,'DEGs.Ind.Mix.models']='unknown'
            else:b.tables.pop()
            self.assertEqual(self.audit(self.count(40),b)[0].verdict,OPEN,failure)

    def test_scope_is_not_selected_by_numeric_match(self):
        b,_=self.bundle(contrast='early')
        parts=self.audit(self.count(40),b,'early-pathology and no-pathology groups were compared')
        self.assertEqual(parts[0].verdict,OPEN)
        b,_=self.bundle();other,_=self.bundle(8)
        for t in other.tables:t.rel_path='data/other.xlsx'
        b.tables+=other.tables
        self.assertEqual(self.audit(self.count(40),b)[0].verdict,OPEN)

    def test_specificity_uses_neural_union_without_glial_overlap(self):
        for contrast,context,text in [
            ('pathology','AD-pathology comparisons.','The vast majority of DEGs ({pct}%) were perturbed only in neurons or in a single glial cell type, which indicates that these perturbations are strongly cell-type specific (Fig. 1h).'),
            ('early','Comparison of the early-pathology and no-pathology groups.','Both up- and downregulated DEGs were highly cell-type specific, with nearly all genes ({pct}%) perturbed either in neurons (excitatory and inhibitory) or in a single glial cell type.')]:
            b,sets=self.bundle(contrast=contrast);union=set.union(*sets.values())
            valid=0
            for gene in union:
                membership={c for c,genes in sets.items() if gene in genes}
                valid+=membership <= {'Ex','In'} or (len(membership)==1 and not membership <= {'Ex','In'})
            pct=f'{valid/len(union)*100:.2f}'
            good=self.audit(text.format(pct=pct),b,context)
            self.assertEqual(good[0].verdict,YES)
            self.assertEqual(self.audit(text.format(pct='100'),b,context)[0].verdict,NO)
            altered=text.format(pct=pct).replace('were perturbed','were not perturbed').replace('were highly','were not highly')
            self.assertEqual(self.audit(altered,b,context)[0].verdict,OPEN)
            restricted=text.format(pct=pct)[:-1]+' in women.'
            self.assertEqual(self.audit(restricted,b,context)[0].verdict,OPEN)

    def test_claim_recovery_accepts_wrong_numbers_without_verifying(self):
        self.assertTrue(recognizes_gene_claim(self.count(9999)))
        b,_=self.bundle();self.assertEqual(self.audit(self.count(9999),b)[0].verdict,NO)
        self.assertFalse(recognizes_gene_claim('We used differential expression analysis.'))

    def test_spanning_headers_keep_distinct_contrasts(self):
        rows=[['no-pathology vs pathology differential expression',None,'no-pathology vs early-pathology differential expression',None],['gene','score','gene','score']]
        groups=column_group_labels(rows,1,['gene','score','gene__2','score__2'])
        self.assertNotEqual(groups['score'],groups['score__2'])

    def test_figure_caption_requires_unique_reference_and_contrast(self):
        pages=[SimpleNamespace(text='Fig. 8 | Gene analysis. log2(mean gene expression in AD-pathology/mean gene expression in no-pathology).')]
        self.assertTrue(cited_figure_context('Genes were specific (Fig. 8h).',pages))
        self.assertFalse(cited_figure_context('Genes were specific (Fig. 7h).',pages))
        self.assertFalse(cited_figure_context('Fig. 8h and Fig. 9a.',pages))
        self.assertFalse(cited_figure_context('Fig. 8h.',pages*2))
        pages[0].text+=' Also early-pathology and late-pathology.'
        self.assertFalse(cited_figure_context('Fig. 8h.',pages))

    def test_correlation_lookup_remains_partial_and_preserves_sex(self):
        b,_=self.bundle()
        t=TableArtifact('data/correlation.xls','xls','S8',2,pd.DataFrame({'trait':['amyloid','amyloid.1'],'median.female':[-.2728,-.2256],'median.male':[-.0101,.1051],'cell.type':['Ex','In']}),excel_range='A2:D4')
        b.tables.append(t);b.registry.sheet_names[t.rel_path]={'S8'};b.registry.valid_files.add(t.rel_path)
        text='In females, excitatory neurons had median correlation, −0.272 (amyloid), and inhibitory neurons had median correlation, −0.225 (amyloid).'
        parts=correlation_components(text,b,'[synthetic | paper.pdf p.1]')
        self.assertEqual([p.verdict for p in parts],[YES,YES,OPEN])
        self.assertEqual(parts[0].evidence_level,'table_agreement')
        self.assertEqual(correlation_components(text.replace('females','males'),b,'source')[0].verdict,OPEN)
        b.tables.append(t)
        self.assertEqual(correlation_components(text,b,'source')[0].verdict,OPEN)

    def test_closed_mathys_correlation_summaries_are_crosschecked_not_reestimated(self):
        t=TableArtifact('data/correlation.xls','xls','S8',2,pd.DataFrame({
            'trait':['nft.3','tangles.3','amyloid.3','plaq_n.3','amyloid','amyloid.1'],
            'median.female':[-.04,-.04,-.1,-.03,-.2728,-.2256],
            'median.male':[.2038,.1655,.1086,.1014,-.0102,.1051],
            'cell.type':['Oli','Oli','Oli','Oli','Ex','In']}),excel_range='A2:D8')
        b,_=self.bundle();b.tables.append(t);b.registry.sheet_names[t.rel_path]={'S8'};b.registry.valid_files.add(t.rel_path)
        claims=[
            ('In males, increased pathology correlated with a global transcriptional activation in oligodendrocytes, as reflected in positive correlation shifts (median correlations, 0.203 (neurofibrillary tangle burden (NFT)); 0.165 (tangles); 0.108 (amyloid); and 0.101 (plaques)) (Fig. 4, top).',4),
            ('In females, increased pathology correlated with a global downregulation (median negative correlation) of gene activity in both excitatory neurons (median correlation, −0.272 (amyloid)) and inhibitory neurons (median correlation, −0.225 (amyloid)).',2),
            ('In males, excitatory neurons showed a qualitatively similar but much less pronounced response (median correlation, −0.01, amyloid).',1),
        ]
        for text,count in claims:
            with self.subTest(text=text[:45]):
                parts=correlation_components(text,b,'[synthetic | paper.pdf p.1]')
                self.assertEqual(len(parts),count+1)
                self.assertTrue(all(p.verdict==YES for p in parts),parts)
                self.assertTrue(all(p.evidence_level=='table_agreement' for p in parts))
                self.assertIn('no se reestimaron las correlaciones ni el bootstrap',parts[-1].calculation.lower())

    def test_mathys_direction_or_comparator_mismatch_stays_open(self):
        t=TableArtifact('data/correlation.xls','xls','S8',2,pd.DataFrame({
            'trait':['amyloid','amyloid.1'],
            'median.female':[-.2728,-.2256],
            'median.male':[.0200,.1051],
            'cell.type':['Ex','In']}),excel_range='A2:D4')
        b,_=self.bundle();b.tables.append(t);b.registry.sheet_names[t.rel_path]={'S8'};b.registry.valid_files.add(t.rel_path)
        text='In males, excitatory neurons showed a qualitatively similar but much less pronounced response (median correlation, 0.02, amyloid).'
        parts=correlation_components(text,b,'source')
        self.assertEqual(parts[0].verdict,YES)  # exact median transcription still holds
        self.assertEqual(parts[-1].verdict,OPEN)  # positive sign contradicts the required female-like direction


class PatientTableTests(unittest.TestCase):
    def test_survival_respects_censoring_and_missing_documentation(self):
        t=TableArtifact('paper.pdf','pdf_table','p.2 Table 7 (patient records)',1,
            pd.DataFrame({'Patient ID':['z1','z2','z3','z4','z5'],'Overall survival (years)&':['1','2','3','4','Unknown']}),
            title_note='Table 7. Characteristics of patients with XYZ1 mutations')
        note='Overall survival was calculated from date of death or last patient contact: patients z1 and z2 were alive at last contact.'
        pages=[SimpleNamespace(page=2,text=note)]
        km=km_from_table(t,pages)
        self.assertEqual(km['median'],3.)
        self.assertEqual(km['n'],4)
        self.assertEqual(km['unknown_followup'],1)
        self.assertEqual(km_from_table(t,[]),None)
        self.assertEqual(km_from_table(t,[SimpleNamespace(page=2,text=note.replace('z2','absent'))]),None)
        reg=EvidenceRegistry('trial',pdf_page_counts={'paper.pdf':2});reg.valid_files.add('paper.pdf')
        text='The patients with XYZ1 mutations had a median overall survival of 3 years compared to 1 year for wild-type patients.'
        parts=patient_components(text,[t],reg,'source',pages)
        self.assertEqual([p.verdict for p in parts],[YES,OPEN])
        self.assertEqual(patient_components(text.replace('of 3','of 9'),[t],reg,'source',pages)[0].verdict,NO)

    def test_real_pdf_geometry_retains_unknown_and_rejects_missing_cell(self):
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import landscape,letter
        for damaged in [False,True]:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'paper.pdf';c=canvas.Canvas(str(p),pagesize=landscape(letter));c.setFont('Helvetica',10)
                c.drawString(60,550,'Table 9. Characteristics of patients with XYZ1 mutations')
                cols=[('Patient ID',80),('Patient age',220),('Sex',380),('Survival',530)]
                for label,x in cols:c.drawCentredString(x,520,label)
                c.line(50,505,700,505)
                for i,(pid,age,sex,surv) in enumerate([('X81','21','F','Unknown'),('X52','43','M','8.4'),('X93','35','F','2.1')]):
                    for j,(value,(_,x)) in enumerate(zip([pid,age,sex,surv],cols)):
                        if damaged and i==1 and j==1:continue
                        c.drawCentredString(x,490-i*18,value)
                c.line(50,435,700,435);c.drawString(60,420,'Summary of patient records');c.line(50,405,700,405);c.save()
                reg=EvidenceRegistry('trial');_,tables=read_pdf_artifact(p,'paper.pdf',reg)
                recovered=[t for t in tables if 'patient records' in t.sheet_or_object]
                if damaged:self.assertEqual(recovered,[])
                else:
                    self.assertEqual(len(recovered),1)
                    self.assertEqual(recovered[0].df.iloc[0].tolist(),['X81','21','F','Unknown'])

    def test_mean_does_not_certify_missing_comparator(self):
        t=TableArtifact('paper.pdf','pdf_table','p.2 Table 4 (patient records)',1,pd.DataFrame({'Patient ID':['x1','x2','x3'],'Patient age (years)*':['20','30','40']}),title_note='Table 4. Characteristics of patients with ABC1 mutations')
        r=EvidenceRegistry('trial',pdf_page_counts={'paper.pdf':2});r.valid_files.add('paper.pdf')
        parts=patient_components('The mean age of 30 years for ABC1-mutated patients was lower than 50 years for wild-type patients.',[t],r,'source')
        self.assertEqual([p.verdict for p in parts],[YES,OPEN])
        self.assertNotIn('%',parts[0].calculation)
        self.assertEqual(patient_components('The mean age of 40 years for ABC1-mutated patients.',[t],r,'source')[0].verdict,NO)
        self.assertEqual(patient_components('The mean age of 30 years for ABC1-mutated patients in women.',[t],r,'source')[0].verdict,OPEN)
