"""Artículos, tablas y propuestas de agente sintéticos compartidos por las pruebas."""
from types import SimpleNamespace

import pandas as pd

from engine.ingesta import EvidenceRegistry, TableArtifact
from engine.verificador import ClaimAudit


def make_pdf_text_bytes(text: str) -> bytes:
    """Genera un PDF mínimo válido sin dependencias pesadas usando reportlab."""
    from io import BytesIO
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    y = 750
    for line in text.splitlines():
        c.drawString(45, y, line[:100])
        y -= 14
        if y < 50:
            c.showPage()
            y = 750
    c.save()
    return buf.getvalue()


def new_paper(root, binomial=False):
    folder=root/'orbital_photometry_new';folder.mkdir()
    (folder/'paper.pdf').write_bytes(make_pdf_text_bytes('''Independent orbital photometry experiment
Abstract
We observed a median stellar flux of 14.5 units in 31 observations (Table 1).
The telescope detected 19 transient events among 31 observations (61.3%).
Methods
Calibrated fluxes were recorded once per orbit. Raw records were not supplied.
Results
The calibrated stellar flux ranged from 8.2 to 23.7 units across orbital observations.
Data availability
Code: https://github.com/example/orbital-study
Dataset: 10.5281/zenodo.1234567
'''))
    if binomial:
        (folder/'paper.pdf').write_bytes(make_pdf_text_bytes("""Independent transient detection experiment
Abstract
The telescope detected 19 of 31 transient events (61.3%; P = 0.08).
Methods
We used an exact binomial test for telescope transient events.
The null hypothesis probability was 0.5 and the alternative was two-sided.
Results
The telescope detected 19 of 31 transient events (61.3%; P = 0.08).
"""))
    (folder/'README.md').write_text('Synthetic fixture for execution tests, not a scientific paper. No raw records supplied.')
    return folder


def action(name, **kwargs):
    return dict(action=name,query="",source_id="",groups=[],claim_quote="",diagnosis="",missing=[],evidence=[],binomial=None,**{}) | kwargs


def fixture():
    t=TableArtifact('observations.csv','csv','',1,pd.DataFrame({
        'patient id':[str(i) for i in range(8)],'tumor type':['A']*4+['B']*4,
        'test result':['positive']+['negative']*3+['positive']*3+['negative']}))
    registry=EvidenceRegistry('synthetic',valid_files={'observations.csv'},line_counts={'observations.csv':9})
    b=SimpleNamespace(paper_id='synthetic',tables=[t],main_pdf=None,supplement_pdfs=[],doc_files={},registry=registry)
    registry.pdf_page_counts["paper.pdf"] = 1
    source = registry.register_citation("paper.pdf", "p.1")
    c=ClaimAudit(1,'The sensitivities (25 to 75%) to detect two cancer types (A and B).',source, 'No se puede evaluar','',[])
    return b,c


def retrieval_bundle():
    registry=EvidenceRegistry('trial',valid_files={'paper.pdf','data.csv'},pdf_page_counts={'paper.pdf':2},line_counts={'data.csv':4})
    pdf=SimpleNamespace(rel_path='paper.pdf',is_correction=False,is_supplement=False,pages=[
        SimpleNamespace(page=1,text='The treatment reduced mortality by 25 percent among patients. We compared randomized groups using a prespecified survival analysis.'),
        SimpleNamespace(page=2,text='Mortality was assessed with blinded adjudication and complete follow-up records.')])
    table=TableArtifact('data.csv','csv','',1,pd.DataFrame({'patient_id':['A','B'],'mortality':[0,1]}))
    return SimpleNamespace(paper_id='trial',registry=registry,main_pdf=pdf,supplement_pdfs=[],tables=[table],doc_files={})
