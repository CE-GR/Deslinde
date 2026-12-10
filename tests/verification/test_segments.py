import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from engine.segments import clean_editorial_lines, join_page_continuations
from engine.verifier import split_academic_sentences, build_paper_claims
from engine.ingestion import ingest_paper_folder
from engine.ai.sentence_classifier import ScientificSentenceClassifier
from engine.cited_resources import discover_resources


class ProseReconstructionTests(unittest.TestCase):
    def pages(self, a, b):
        return [SimpleNamespace(page=i, text=t, sections_found=['Results'])
                for i, t in enumerate((a, b), 1)]

    def test_continuation_preserves_numbers_words_and_two_pages(self):
        a = 'We found 12 events in the treated samples and only a single\n\n/ www.sciencexpress.org / 4 September 2008 / Page 1 / 10.1126/science.1164382\n'
        b = 'event in the control samples (P < 0.05) (Table 3).\nFurther analyses were required.'
        pages = self.pages(a, b)
        bodies, joins = join_page_continuations(pages, {p.page:p.text for p in pages})
        self.assertEqual(len(joins), 1)
        self.assertEqual(joins[0]['pages'], [1, 2])
        self.assertIn('single event', joins[0]['text'])
        self.assertIn('P < 0.05', joins[0]['text'])
        self.assertEqual(joins[0]['text'], ' '.join(' '.join(f['text'] for f in joins[0]['fragments']).split()))
        self.assertEqual(pages[0].text, a)
        self.assertNotIn('September', bodies[1])
        self.assertEqual(bodies[2], 'Further analyses were required.')

    def test_lowercase_figure_abbreviation_does_not_cut_claim(self):
        text = 'Five tumors carried a mutation (fig. S2 and Table 4). We observed three additional cases.'
        parts = split_academic_sentences(text)
        self.assertEqual(parts, ['Five tumors carried a mutation (fig. S2 and Table 4).', 'We observed three additional cases.'])

    def test_no_join_across_completed_sentence_heading_or_table(self):
        start = 'We found twelve events in the treated samples with'
        for a,b in [(start+'.', 'another cohort was examined. Further tests followed.'),
                    (start, 'Methods\nanother cohort was examined. Further tests followed.'),
                    (start, 'another cohort\n\nResults\nwas examined. Further tests followed.'),
                    (start, 'samples    count    total. Further tests followed.'),
                    ('Results', 'another cohort was examined. Further tests followed.')]:
            pages=self.pages(a,b)
            self.assertEqual(join_page_continuations(pages,{p.page:p.text for p in pages})[1],[],(a,b))
        pages=self.pages(start,'another cohort was examined. Further tests followed.')
        self.assertEqual(join_page_continuations(pages,{p.page:p.text for p in pages},blocked_after={1})[1],[])
        pages[1].page=3
        self.assertEqual(join_page_continuations(pages,{p.page:p.text for p in pages})[1],[])

    def test_footer_removal_requires_full_editorial_signature(self):
        text='The source / www.sciencexpress.org / provided 12 records in September 2008.'
        self.assertEqual(clean_editorial_lines(text),text)

    def test_pipeline_has_two_page_citation_and_does_not_verify_missing_data(self):
        from reportlab.pdfgen import canvas
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'README.md').write_text('# Unseen material yield experiment')
            c=canvas.Canvas(str(root/'paper.pdf'))
            c.drawString(40,760,'Results')
            c.drawString(40,730,'We observed a mean yield of 12.5 grams in the treated samples and a lower')
            c.showPage()
            c.drawString(40,760,'mean yield of 9.5 grams in controls (P < 0.01).')
            c.drawString(40,730,'Further measurements were planned for another experiment.')
            c.save()
            bundle=ingest_paper_folder(root)
            claims,_,metrics=build_paper_claims(bundle,ScientificSentenceClassifier(),[],[])
            joined=[x for x in claims if '12.5' in x.claim_text]
            self.assertEqual(len(joined),1)
            self.assertIn('9.5',joined[0].claim_text)
            self.assertIn('p.1, p.2',joined[0].source_citation)
            self.assertTrue(bundle.registry.validate_citation(joined[0].source_citation))
            self.assertEqual(joined[0].verdict,'No se puede evaluar')
            self.assertIn('P < 0.01',joined[0].execution_trace['p_values_not_reproduced'])
            self.assertEqual(len(metrics['page_continuation_joins']),1)


class LiteralResourceTests(unittest.TestCase):
    def resources(self,text):
        bundle=SimpleNamespace(paper_id='new',file_hashes={'paper.pdf':'sourcehash'},
                               main_pdf=SimpleNamespace(pages=[SimpleNamespace(page=3,text=text)]))
        return discover_resources([bundle])['papers'][0]['resources']

    def test_www_source_is_kept_literal_and_scheme_is_only_a_candidate(self):
        r=self.resources('Supporting Online Material\nwww.sciencemag.org/cgi/content/full/1164382/DC1')[0]
        self.assertEqual(r['literal_pointer'],'www.sciencemag.org/cgi/content/full/1164382/DC1')
        self.assertEqual(r['resolution_candidate'],'https://'+r['literal_pointer'])
        self.assertFalse(r['retrieved']);self.assertFalse(r['used_as_evidence'])

    def test_wrapped_path_keeps_literal_page_text(self):
        r=self.resources('Data: https://data.example.org/docs/\nomics.htm')[0]
        self.assertEqual(r['literal_pointer'],'https://data.example.org/docs/\nomics.htm')
        self.assertEqual(r['resolution_candidate'],'https://data.example.org/docs/omics.htm')
        self.assertEqual(r['locations'][0]['source_sha256'],'sourcehash')

    def test_prose_is_not_appended_and_assessment_is_excluded(self):
        r=self.resources('https://data.example.org/\nWe found data.')[0]
        self.assertEqual(r['resolution_candidate'],'https://data.example.org/')
        r=self.resources('Published correction: www.example.org/notice')[0]
        self.assertEqual(r['status'],'external_assessment_not_eligible_for_retrieval')


if __name__=='__main__':unittest.main()
