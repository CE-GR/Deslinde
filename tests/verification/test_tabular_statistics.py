import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import openpyxl
import pandas as pd

from engine.verification.tabular_statistics import matrices, paired_counts, reproduce_matrix
from engine.ingestion import EvidenceRegistry, TableArtifact, load_csv_artifact, load_xlsx_artifacts
from engine.verification.measurements import YES, NO, OPEN
from engine.verification.group_summaries import compare_row


class TabularReproductionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)
        self.reg = EvidenceRegistry("unseen", pdf_page_counts={"paper.pdf":1})
        self.page = NS(page=1, text="The full dataset contains 6 observations. One sample per row.",
                       raw_text="Table 5\nSpearman correlation matrix.\nmass length\nmass 1 -1\nlength -1 1\n")
        self.data = TableArtifact("data/orchard.csv","csv","",1,
                                  pd.DataFrame({"mass":[1,1,2,4,5,9],"length":[8,8,7,5,4,1]}))
        self.reg.line_counts[self.data.rel_path] = 7
        self.bundle = NS(main_pdf=NS(rel_path="paper.pdf",pages=[self.page]),registry=self.reg,
                         tables=[self.data],doc_files={})

    def audit(self):
        m, = matrices(self.page)
        return [c.verdict for c in reproduce_matrix(m,self.bundle,"[unseen | paper.pdf p.1 Table 5]")]

    def test_group_correlation_ties_and_changed_published_cell(self):
        self.assertEqual(self.audit(),[YES, YES, YES])
        self.page.raw_text = self.page.raw_text.replace("mass 1 -1","mass 1 0.50")
        self.assertEqual(self.audit(),[YES,NO,YES])

    def test_incomplete_ambiguous_and_constant_data(self):
        for condition in ("truncated","missing","ambiguous","constant","wrong_size"):
            with self.subTest(condition=condition):
                original = self.data.df.copy()
                if condition=="truncated": self.data.truncated=True
                if condition=="missing": self.data.df.loc[0,"mass"]=None
                if condition=="ambiguous": self.bundle.tables.append(self.data)
                if condition=="constant": self.data.df["mass"]=5
                if condition=="wrong_size": self.data.df=self.data.df.iloc[:-1]
                self.assertEqual(self.audit(),[OPEN])
                self.bundle.tables=[self.data]
                self.data.truncated=False
                self.data.df = original

    def test_unparsed_scope_and_missing_row(self):
        text = self.page.raw_text
        for changed in (text.replace("matrix.","matrix in older subjects."),text.replace("length -1 1",""),
                        text+"Adjusted for age.",text.replace("Spearman","Partial Spearman")):
            self.page.raw_text=changed
            self.assertFalse(matrices(self.page))

    def test_semicolon_and_excel_data_extent(self):
        p=self.path/"labels.csv"
        p.write_text('name;value\n"two, fruits";1\n"many; seeds";2\n')
        self.assertEqual(load_csv_artifact(p,p.name,self.reg)[0].df.to_dict("list"),
                         {"name":["two, fruits","many; seeds"],"value":[1,2]})
        p=self.path/"table.xlsx"
        w=openpyxl.Workbook()
        ws=w.active
        ws.append(["mass",None,"width"])
        ws.append([2,11,5])
        ws["F5"].number_format='0.00'
        w.save(p)
        t=load_xlsx_artifacts(p,p.name,self.reg)[0]
        self.assertEqual(t.df.shape,(1,3))
        self.assertEqual(t.excel_range,"A1:C2")

    def test_group_counts_bound_to_names_not_sizes(self):
        a=TableArtifact("data/plots-south.csv","csv","",1,pd.DataFrame({"a":[1,2],"b":[3,4]}))
        b=TableArtifact("data/plots-north.csv","csv","",1,pd.DataFrame({"a":[1,2,3],"b":[3,4,5]}))
        self.bundle.tables=[b,a]
        self.bundle.doc_files={"data/plots.names":"The datasets contain north and south samples."}
        for t in (a,b):self.reg.line_counts[t.rel_path]=len(t.df)+1
        def check(s):return [c.verdict for c in paired_counts(s,self.bundle,"src")]
        statement="Our dataset contains 3 north and 2 south samples."
        self.assertEqual(check(statement),[YES,YES])
        self.assertEqual(check(statement.replace("3 north","2 north")),[NO,YES])
        self.bundle.tables=[a]
        self.assertEqual(check(statement),[OPEN])
        self.bundle.tables=[a,b]
        self.page.text="Multiple samples per row."
        self.assertEqual(check(statement),[OPEN])
        self.assertIsNone(paired_counts(statement[:-1]+" after exclusions.",self.bundle,"src"))

    def test_group_stats_against_raw_rows(self):
        a=TableArtifact("first.csv","csv","",1,pd.DataFrame({"length":[2,3,4]}))
        b=TableArtifact("second.csv","csv","",1,pd.DataFrame({"length":[20,30,40]}))
        line="Length (mm)   2   4   3   20   40   30"
        self.assertTrue(all(c[-1] for c in compare_row(line,[a,b])))
        self.assertFalse(compare_row(line.replace("40   30","40   35"),[a,b])[-1][-1])
        self.assertIsNone(compare_row(line.replace("Length","Depth"),[a,b]))

    def test_explicit_row_negation_and_unrelated_sources(self):
        a, b = (TableArtifact(f"data/orchard-{g}.csv", "csv", "", 1, pd.DataFrame({"a":[1,2],"b":[2,3]}))
                for g in ("low", "high"))
        self.bundle.tables=[a,b]
        self.bundle.doc_files={"data/orchard.names":"The low and high datasets."}
        self.page.text="There is not one sample per row."
        self.assertEqual(paired_counts("Our dataset contains 2 low and 2 high samples.",self.bundle,"src")[0].verdict, OPEN)

    def test_hdf_duration_is_only_a_file_check(self):
        import h5py
        from engine.verification.hdf_signals import inspect_signals
        from engine.verifier import DataCheckItem
        file=self.path/"run.h5"
        with h5py.File(file,"w") as f:
            sig=f.create_dataset("sensor/series",data=[0.0,1.0,-1.0,0.0])
            sig.attrs.update(Xspacing=0.25,Xunits="second",Npoints=4)
        bundle=NS(folder=self.path,file_hashes={file.name:""},registry=self.reg)
        for expected in ("verified","failed"):
            with self.subTest(expected=expected):
                if expected=="failed":
                    with h5py.File(file,"r+") as f:f["sensor/series"][1]=float("nan")
                checks=[]
                inspect_signals(bundle,checks,DataCheckItem)
                check,=[c for c in checks if "signal_structure" in c.tags]
                self.assertEqual(check.category,expected)
                self.assertTrue(self.reg.validate_citation(check.citations[0]))
                self.assertIn("4 Hz y 1 s",check.summary)

    def test_scanned_pdf_english_on_normal_reader(self):
        import shutil
        from PIL import Image, ImageDraw, ImageFont
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader
        from engine.ingestion import read_pdf_artifact
        if not all(shutil.which(cmd) for cmd in ("pdftoppm", "tesseract", "pdftotext")):
            self.skipTest("OCR requiere Poppler y Tesseract")
        page = Image.new("RGB", (1200,300), "white")
        font = ImageFont.load_default(size=32)
        ImageDraw.Draw(page).multiline_text((30,35), "Results from orchard measurements\nThe dataset contains 75 observations.\nSamples were measured twice.", font=font, fill="black",spacing=14)
        path = self.path/"scan.pdf"
        pdf=canvas.Canvas(str(path),pagesize=(600,150))
        pdf.drawImage(ImageReader(page),0,0,width=600,height=150)
        pdf.save()
        artifact,_=read_pdf_artifact(path,"paper.pdf",self.reg)
        self.assertTrue(artifact.pages[0].ocr_used)
        self.assertIn("75 observations",artifact.pages[0].text)
