"""Optional QASPER-trained paragraph ranker. Scores remain unverified leads."""
import hashlib
import json
from pathlib import Path

import numpy as np

from recuperador_evidencia import LocalEncoder, reading_features

ROOT = Path(__file__).resolve().parent


def load_weights(path):
    with np.load(path, allow_pickle=False) as model:
        if str(model['feature_schema']) != 'qasper_reading_v1':
            raise ValueError('Esquema del recuperador incompatible')
        weights = np.asarray(model['weights'], dtype=np.float64)
    if weights.shape != (5,) or not np.isfinite(weights).all():
        raise ValueError('Pesos del recuperador inválidos')
    return weights


class AdaptedRetriever:
    def __init__(self, model_dir=None, encoder=None):
        self.model_dir = Path(model_dir or ROOT/'modelos_evidencia')
        self.weights = load_weights(self.model_dir/'lector_qasper.npz')
        self.cross = encoder or LocalEncoder('crossencoder', self.model_dir/'crossencoder')

    def rank(self, query, documents, top_k=3):
        if top_k < 1:
            raise ValueError('top_k debe ser positivo')
        if not documents:
            return []
        raw = self.cross.encode([(query, d) for d in documents])
        scores = reading_features(query, documents, raw) @ self.weights
        if not np.isfinite(scores).all():
            raise ValueError('Puntuaciones no finitas')
        return [{'index': int(i), 'relevance_score': float(scores[i]), 'status': 'Pista sin verificar'}
                for i in np.argsort(-scores, kind='stable')[:top_k]]


def approved_default(model_dir=None):
    """Fail back to the previous default if any validated artifact has changed."""
    folder = Path(model_dir or ROOT/'modelos_evidencia')
    path = folder/'lector_qasper_aprobacion.json'
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text())
        if not data.get('eligible_as_default'):
            return False
        required = {'lector_qasper.npz', 'crossencoder/model.onnx', 'crossencoder/tokenizer.json'}
        if set(data['artifact_hashes']) != required:
            return False
        for name, expected in data['artifact_hashes'].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest() != expected:
                return False
        load_weights(folder/'lector_qasper.npz')
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False
