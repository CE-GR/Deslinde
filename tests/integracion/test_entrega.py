"""Release boundaries: source pointers cannot become scientific evidence."""
import json
from pathlib import Path
from tests.rutas import PROJECT_ROOT
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from motor.coleccion import rubric_verdict
from motor.recursos_citados import discover_resources


class ReleaseBoundaryTests(unittest.TestCase):
    def test_resource_pointer_retains_page_and_is_not_evidence(self):
        page = SimpleNamespace(page=4, text="Data deposited under GSE123456; Table S5. https://data.example.org/data.csv")
        bundle = SimpleNamespace(main_pdf=SimpleNamespace(pages=[page]), paper_id="unseen", file_hashes={"paper.pdf":"abc"})
        result = discover_resources([bundle])
        self.assertFalse(result["automatic_downloads"])
        resources = result["papers"][0]["resources"]
        self.assertEqual({r["kind"] for r in resources}, {"url", "accession", "supplement_reference"})
        for resource in resources:
            self.assertFalse(resource["retrieved"])
            self.assertFalse(resource["used_as_evidence"])
            self.assertEqual(resource["locations"][0]["page"], 4)

    def test_external_assessment_pointer_is_flagged(self):
        bundle = SimpleNamespace(main_pdf=SimpleNamespace(pages=[SimpleNamespace(page=2,text="Published retraction https://example.org/notice")]),paper_id="x",file_hashes={})
        resource = discover_resources([bundle])["papers"][0]["resources"][0]
        self.assertEqual(resource["status"], "external_assessment_not_eligible_for_retrieval")

    def test_judging_command_rejects_tampered_weights_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"ejecutar_jurado.py").write_bytes((PROJECT_ROOT/"ejecutar_jurado.py").read_bytes())
            (root/"modelos/clasificador").mkdir(parents=True)
            (root/"modelos/clasificador/modelo_jurado.sha256.json").write_text(json.dumps({"modelo_oraciones.json":"wrong"}))
            (root/"entrada").mkdir()
            run = subprocess.run([sys.executable, str(root/"ejecutar_jurado.py"),"--entrada",str(root/"entrada"),"--salida",str(root/"salida")], capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn("Modelo ausente o modificado",run.stderr)
            self.assertFalse((root/"salida").exists())

    def test_official_labels(self):
        self.assertEqual([rubric_verdict(v) for v in ["Verificado","Contradicho","No se puede evaluar"]], ["Verified","Contradicted","Cannot be assessed"])


if __name__ == "__main__":
    unittest.main()
