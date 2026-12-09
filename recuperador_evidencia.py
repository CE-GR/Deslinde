"""Modelos locales de relevancia. Sus puntuaciones nunca son veredictos científicos."""
from collections import Counter
import math
from pathlib import Path
import re
import time

import numpy as np

ROOT=Path(__file__).resolve().parent
TOKEN=re.compile(r'[a-z]+|\d+(?:\.\d+)?')

def words(text):return TOKEN.findall(text.lower())

def lexical_scores(query, documents):
    """BM25 calculado sobre el conjunto de pasajes candidatos del documento."""
    tokens=[words(d) for d in documents];q=set(words(query));n=len(tokens)
    if not n:return np.empty(0,dtype=np.float32)
    avg=sum(map(len,tokens))/n or 1
    df=Counter(t for ts in tokens for t in set(ts))
    scores=[]
    for ts in tokens:
        counts=Counter(ts);score=0.0
        for term in q:
            freq=counts[term]
            if freq:score+=math.log(1+(n-df[term]+.5)/(df[term]+.5))*freq*2.2/(freq+1.2*(.25+.75*len(ts)/avg))
        scores.append(score)
    return np.asarray(scores,dtype=np.float32)


class LocalEncoder:
    def __init__(self,kind,folder=None,threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if kind not in ('minilm','crossencoder'):raise ValueError('Modelo desconocido')
        self.kind=kind;folder=Path(folder or ROOT/'modelos_evidencia'/kind)
        self.tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(folder/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        self.input_names={i.name for i in self.session.get_inputs()}
        self.inference_stats={'onnx_batches':0,'sequences_scored':0,'input_tokens':0,'inference_seconds':0.0}

    def encode(self,texts,batch=16,progress=None):
        arrays=[]
        for start in range(0,len(texts),batch):
            encoded=self.tokenizer.encode_batch(texts[start:start+batch])
            feed={'input_ids':np.array([x.ids for x in encoded],dtype=np.int64),
                  'attention_mask':np.array([x.attention_mask for x in encoded],dtype=np.int64),
                  'token_type_ids':np.array([x.type_ids for x in encoded],dtype=np.int64)}
            started=time.monotonic()
            output=self.session.run(None,{k:v for k,v in feed.items() if k in self.input_names})[0]
            self.inference_stats['inference_seconds']+=time.monotonic()-started
            self.inference_stats['onnx_batches']+=1
            self.inference_stats['sequences_scored']+=len(encoded)
            self.inference_stats['input_tokens']+=int(feed['attention_mask'].sum())
            if self.kind=='minilm':
                if output.ndim!=3:raise ValueError('Salida de embedding inesperada')
                mask=feed['attention_mask'][...,None]
                pooled=(output*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1)
                output=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)
            else:
                if output.ndim!=2 or output.shape[1]!=1:raise ValueError('Salida de relevancia inesperada')
                output=output[:,0]
            arrays.append(np.asarray(output,dtype=np.float32))
            if progress:progress(min(start+batch,len(texts)),len(texts))
        return np.concatenate(arrays) if arrays else np.empty((0,384) if self.kind=='minilm' else (0,),dtype=np.float32)


def features(query,documents,dense,cross):
    lexical=lexical_scores(query,documents)
    lexical=lexical/max(float(lexical.max(initial=0)),1e-8)
    q=set(words(query));numbers={w for w in q if w[0].isdigit()}
    rows=[]
    for i,doc in enumerate(documents):
        d=set(words(doc))
        rows.append([float(lexical[i]),float(dense[i]),float(cross[i])/8,
                     len(q&d)/max(len(q),1),len(numbers&d)/max(len(numbers),1),
                     min(len(words(doc))/max(len(words(query)),1),5)/5])
    return np.asarray(rows,dtype=np.float32)


def reading_features(query, documents, cross):
    """Five bounded relevance features; no evidence truth or result values."""
    if len(documents) != len(cross):
        raise ValueError('Cada pasaje necesita una puntuación')
    return features(query, documents, np.zeros(len(documents)), cross)[:, [0, 2, 3, 4, 5]]


class EvidenceRetriever:
    def __init__(self,strategy='crossencoder',model_dir=None):
        if strategy not in ('bm25','minilm','crossencoder','hybrid'):raise ValueError('Estrategia desconocida')
        self.strategy=strategy;self.model_dir=Path(model_dir or ROOT/'modelos_evidencia')
        self.dense=LocalEncoder('minilm',self.model_dir/'minilm') if strategy in ('minilm','hybrid') else None
        self.cross=LocalEncoder('crossencoder',self.model_dir/'crossencoder') if strategy in ('crossencoder','hybrid') else None
        if strategy=='hybrid':
            with np.load(self.model_dir/'hibrido_experimental.npz',allow_pickle=False) as model:self.weights=model['weights']

    def rank(self,query,documents,top_k=3):
        if not documents:return []
        if top_k<1:raise ValueError('top_k debe ser positivo')
        if self.strategy=='bm25':score=lexical_scores(query,documents)
        else:
            dense=self.dense.encode([query,*documents]) if self.dense else None
            similarity=dense[1:]@dense[0] if dense is not None else None
            cross=self.cross.encode([(query,d) for d in documents]) if self.cross else None
            score=(similarity if self.strategy=='minilm' else cross if self.strategy=='crossencoder'
                   else features(query,documents,similarity,cross)@self.weights)
        if not np.isfinite(score).all():raise ValueError('Puntuaciones no finitas')
        return [{'index':int(i),'relevance_score':float(score[i]),'status':'Pista sin verificar'}
                for i in np.argsort(-score,kind='stable')[:top_k]]
