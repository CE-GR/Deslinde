"""Real inference visibility and launcher selection; no external API calls."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from motor.ia.clasificador import ScientificSentenceClassifier
from tests.fixtures import new_paper

from tests.rutas import PROJECT_ROOT as ROOT


class ModelActivationTests(unittest.TestCase):
    def test_classifier_counts_real_inference_not_empty_input(self):
        model=ScientificSentenceClassifier()
        self.assertEqual(model.inference_calls,0)
        model.classify('',1,1)
        self.assertEqual(model.inference_calls,0)
        model.classify('We observed a 12% reduction in the measured outcome.',1,1,'Results')
        self.assertEqual(model.inference_calls,1)

    @unittest.skipUnless((ROOT/'modelos/recuperacion/crossencoder/model.onnx').is_file(),'Local neural model not installed')
    def test_neural_cli_records_real_calls_without_changing_scientific_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);paper=new_paper(folder)
            env=dict(os.environ);env.pop('GEMINI_API_KEY',None)
            reports=[]
            for strategy in ('bm25','crossencoder'):
                out=folder/strategy
                run=subprocess.run([sys.executable,str(ROOT/'ejecutar_jurado.py'),'--entrada',str(paper),'--salida',str(out),
                                    '--pistas',strategy,'--agente','gemini'],capture_output=True,text=True,env=env,timeout=90)
                self.assertEqual(run.returncode,0,run.stderr)
                receipt=json.loads((out/'recibo_jurado.json').read_text())
                report=json.loads((out/'collection_report.json').read_text())
                self.assertGreater(receipt['models']['classifier']['inference_calls'],0)
                self.assertEqual(receipt['agent_status'],'skipped_missing_key')
                self.assertEqual(receipt['models']['gemini']['requests_attempted'],0)
                self.assertEqual(receipt['models']['qwen']['status'],'not_requested')
                self.assertEqual(receipt['api_cost_estimate_usd'],0)
                reports.append([(c['claim_text'],c['verdict'],c['components'],c['evidence_citations']) for p in report['reviews'] for c in p['claims']])
                if strategy=='crossencoder':
                    activity=receipt['models']['retrieval']['crossencoder']
                    self.assertTrue(activity['used'])
                    self.assertGreater(activity['onnx_batches'],0)
                    self.assertGreater(activity['sequences_scored'],0)
                    self.assertGreater(activity['input_tokens'],0)
                    self.assertIn('local tokens',run.stdout)
                else:self.assertEqual(receipt['models']['retrieval'],{})
            self.assertEqual(*reports)

    def test_requested_missing_neural_model_never_silently_runs_as_bm25(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'paper').mkdir()
            for name in ('ejecutar_jurado.py','modelos/clasificador/modelo_oraciones.npz',
                         'modelos/clasificador/modelo_oraciones.json','modelos/clasificador/modelo_jurado.sha256.json'):
                (folder/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT/name,folder/name)
            run=subprocess.run([sys.executable,str(folder/'ejecutar_jurado.py'),'--entrada',str(folder/'paper'),
                                '--salida',str(folder/'out'),'--pistas','crossencoder'],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('local model manifest',run.stderr)
            self.assertFalse((folder/'out').exists())

    @unittest.skipUnless((ROOT.parent/'ejecutar_deslinde.sh').is_file(),'Workspace launcher not distributed here')
    def test_launcher_selects_modes_and_preserves_paths_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);launcher=folder/'ejecutar_deslinde.sh'
            shutil.copy2(ROOT.parent/launcher.name,launcher)
            binary=folder/'entrega_jurado_final/validacion_entorno/.venv/bin/python';binary.parent.mkdir(parents=True)
            binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n');binary.chmod(0o755)
            for mode,subdir,agent in [('local','deslinde','none'),('ligero','entrega_jurado_final/deslinde','none'),('gemini','deslinde','gemini'),('qwen','deslinde','qwen')]:
                run=subprocess.run(['bash',str(launcher),'--modo',mode,'paper with spaces','output with spaces'],capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr);args=run.stdout.splitlines()
                self.assertIn(str(folder/subdir/'ejecutar_jurado.py'),args)
                self.assertEqual(args[args.index('--entrada')+1],'paper with spaces')
                self.assertEqual(args[args.index('--salida')+1],'output with spaces')
                self.assertEqual(args[args.index('--agente')+1],agent)
                if mode!='ligero':self.assertEqual(args[args.index('--pistas')+1],'crossencoder')

    @unittest.skipUnless((ROOT.parent/'abrir_demo.sh').is_file(),'Workspace viewer launcher not distributed here')
    def test_viewer_opens_latest_completed_run_not_static_or_partial_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);launcher=folder/'abrir_demo.sh'
            shutil.copy2(ROOT.parent/launcher.name,launcher)
            binary=folder/'entrega_jurado_final/validacion_entorno/.venv/bin/python';binary.parent.mkdir(parents=True)
            binary.symlink_to(sys.executable)
            for name,stamp,complete in [('old',100,True),('new',200,True),('partial',300,False)]:
                p=folder/'resultados'/name;p.mkdir(parents=True)
                html=p/'index.html';html.write_text(name);os.utime(html,(stamp,stamp))
                if complete:(p/'recibo_jurado.json').write_text('{}')
            fake=folder/'bin';fake.mkdir();opener=fake/'xdg-open'
            opener.write_text('#!/bin/sh\nprintf "%s\\n" "$1"\n');opener.chmod(0o755)
            env=dict(os.environ);env['PATH']=str(fake)+os.pathsep+env.get('PATH','')
            run=subprocess.run(['bash',str(launcher)],capture_output=True,text=True,env=env)
            self.assertEqual(run.returncode,0,run.stderr)
            self.assertEqual(run.stdout.splitlines()[-1],str(folder/'resultados/new/index.html'))


if __name__=='__main__':unittest.main()
