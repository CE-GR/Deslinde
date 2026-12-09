"""Pistas de fuentes locales para pendientes, separadas de las pruebas verificadas."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

from motor.rutas import RAIZ
import re
import time

from motor.ia.recuperador_evidencia import EvidenceRetriever, words

@dataclass
class EvidenceLead:
    citation: str
    excerpt: str
    source_kind: str
    relevance_score: float
    status: str = 'Pista sin verificar'

def text_chunks(text, limit=160, min_words=8):
    # Keep excerpt text from the actual source. No LLM-generated source passages.
    sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z(])|\n\s*\n',text)
    chunks=[]
    for sentence in sentences:
        tokens=sentence.split()
        for i in range(0,len(tokens),limit):
            piece=' '.join(tokens[i:i+limit])
            if len(piece.split())>=min_words:chunks.append(piece)
    return chunks

def candidate_catalogue(bundle, min_words=8):
    items=[];seen=set()
    def add(cite,text,kind):
        text=' '.join(text.split())
        key=(cite,text)
        if key not in seen and text and bundle.registry.validate_citation(cite):
            seen.add(key);items.append({'citation':cite,'text':text,'kind':kind})
    for pdf in [bundle.main_pdf,*bundle.supplement_pdfs]:
        if pdf is None:continue
        for page in pdf.pages:
            cite=bundle.registry.register_citation(pdf.rel_path,f'p.{page.page}')
            # Some main PDFs contain an editorial-correction link in their header.
            # That does not make every page of the main article a correction.
            kind=('Texto del artículo' if pdf is bundle.main_pdf else 'Corrección editorial'
                  if pdf.is_correction else 'Texto de suplemento')
            for chunk in text_chunks(page.text,min_words=min_words):add(cite,chunk,kind)
    for table in bundle.tables:
        cite=bundle.registry.register_citation(table.rel_path,table.locator_string)
        # A schema is a navigation lead, not a numerical result. Values are not
        # sampled and presented as if they represent the complete dataset.
        columns=[str(c) for c in table.df.columns]
        for start in range(0,max(len(columns),1),30):
            text=f'{table.rel_path} {table.sheet_or_object}. {table.title_note}. Rows: {len(table.df)}. Columns: '+', '.join(columns[start:start+30])
            add(cite,text,'Esquema de tabla; no contiene una reproducción')
    for rel,text in bundle.doc_files.items():
        for i,line in enumerate(text.splitlines(),1):
            if len(line.split())<min_words:continue
            cite=bundle.registry.register_citation(rel,f':L{i}')
            add(cite,line[:1500],'Documentación local')
    return items

def eligible_candidates(claim,catalogue):
    query=' '.join(words(claim))
    selected=[]
    for c in catalogue:
        text=' '.join(words(c['text']))
        if query in text or text in query:continue
        # Prevent OCR/punctuation variants of the claim from becoming its own evidence.
        if SequenceMatcher(None,query,text,autojunk=False).ratio()>=.8:continue
        if not compatible_conditions(claim,c['text']):continue
        selected.append(c)
    return selected

def compatible_conditions(query,candidate):
    """Reject explicitly disjoint strata, without inventing an unstated stratum.

    A passage mentioning both groups remains available for a comparison. Missing
    group labels do not imply agreement; the returned items are still just leads.
    """
    dimensions=[
        {'female':r'\b(?:female|females|women|woman)\b','male':r'\b(?:male|males|men|man)\b'},
        {str(i):r'\bstage\s+(?:'+roman+'|'+str(i)+r')\b' for i,roman in [(1,'I'),(2,'II'),(3,'III'),(4,'IV')]},
    ]
    for dimension in dimensions:
        a={key for key,pattern in dimension.items() if re.search(pattern,query,re.I)}
        b={key for key,pattern in dimension.items() if re.search(pattern,candidate,re.I)}
        if a and b and not a&b:return False
    return True

def add_evidence_leads(bundles,reviews,strategy='crossencoder',retriever=None):
    start=time.monotonic()
    if retriever is not None:
        ranker=retriever
    elif strategy=='qasper':
        from motor.ia.lector_adaptado import AdaptedRetriever
        ranker=AdaptedRetriever()
    else:
        ranker=EvidenceRetriever(strategy)
    total=0;claim_count=0;per_paper_seconds={}
    for bundle,review in zip(bundles,reviews):
        paper_started=time.monotonic()
        assert bundle.paper_id==review.paper_id
        catalogue=candidate_catalogue(bundle)
        for claim in review.claims:
            if claim.verdict!='No se puede evaluar':continue
            candidates=eligible_candidates(claim.claim_text,catalogue)
            # Bound interactive inference. BM25 is a shortlist only, not evidence.
            # For whole-paper search this shortlist differs from the benchmark,
            # which receives citation-resolved abstracts; report that distinction.
            from motor.ia.recuperador_evidencia import lexical_scores
            import numpy as np
            if len(candidates)>30:
                scores=lexical_scores(claim.claim_text,[c['text'] for c in candidates])
                candidates=[candidates[i] for i in np.argsort(-scores,kind='stable')[:30]]
            leads=[]
            for hit in ranker.rank(claim.claim_text,[c['text'] for c in candidates],top_k=3):
                c=candidates[hit['index']]
                if bundle.registry.validate_citation(c['citation']):
                    leads.append(EvidenceLead(c['citation'],c['text'],c['kind'],hit['relevance_score']))
            claim.evidence_leads=leads
            total+=len(leads);claim_count+=bool(leads)
        per_paper_seconds[bundle.paper_id]=round(time.monotonic()-paper_started,6)
    root=RAIZ
    files=[root/'modelos/recuperacion/manifest.json']
    for kind in (('minilm','crossencoder') if strategy=='hybrid' else ('crossencoder',) if strategy=='qasper' else (strategy,) if strategy!='bm25' else ()):
        files.extend([root/f'modelos/recuperacion/{kind}/model.onnx',root/f'modelos/recuperacion/{kind}/tokenizer.json'])
    if strategy=='hybrid':files.append(root/'modelos/recuperacion/hibrido_experimental.npz')
    if strategy=='qasper':
        files.extend([root/'modelos/recuperacion/lector_qasper.npz',root/'modelos/recuperacion/lector_qasper_aprobacion.json',root/'modelos/recuperacion/lector_qasper_card.json'])
    activity={}
    for kind,attribute,model in [('minilm','dense','sentence-transformers/all-MiniLM-L6-v2'),
                                 ('crossencoder','cross','cross-encoder/ms-marco-MiniLM-L6-v2')]:
        encoder=getattr(ranker,attribute,None)
        if encoder is not None and hasattr(encoder,'inference_stats'):
            stats=dict(encoder.inference_stats)
            stats['inference_seconds']=round(stats['inference_seconds'],6)
            activity[kind]={'model':model,'used':stats['onnx_batches']>0,'device':'CPU','provider':'local ONNX Runtime',**stats}
    return {'strategy':strategy,'claims_with_leads':claim_count,'lead_count':total,
            'neural_inference':activity,
            'seconds':round(time.monotonic()-start,2),'per_paper_seconds':per_paper_seconds,'changes_verdicts':False,
            'candidate_scope':'Local paper/supplement passages, table schemas and documentation; BM25 top-30 then rerank.',
            'scores_are_probabilities':False,'external_evidence_used':False,
            'weights_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}}
