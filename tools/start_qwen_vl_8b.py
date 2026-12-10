"""Conservative GPU/CPU split for 8GB VRAM; same context as the 4B pilot."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models" / "qwen"
MODEL=ROOT/'Qwen3-VL-8B-Instruct'

def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true')
    p.add_argument('--port',type=int,default=18081);p.add_argument('--gpu-layers',type=int,default=24)
    a=p.parse_args()
    manifest=MODEL/'manifest.json'
    if not manifest.is_file():raise SystemExit('Missing Qwen installation; run python3 tools/install_qwen.py')
    runtime_path=Path(json.loads(manifest.read_text(encoding='utf-8'))['runtime_path'])
    if runtime_path.parts and runtime_path.parts[0]=='modelos_locales':runtime_path=Path(*runtime_path.parts[1:])
    binary=ROOT/runtime_path
    model=MODEL/'Qwen3VL-8B-Instruct-Q4_K_M.gguf';projector=MODEL/'mmproj-Qwen3VL-8B-Instruct-F16.gguf'
    for file in [binary,model,projector,manifest]:
        if not file.is_file():raise SystemExit('Missing: '+str(file))
    command=[str(binary),'-m',str(model),'--mmproj',str(projector),'--host','127.0.0.1','--port',str(a.port),
             '-c','8192','-np','1','-t','8','-tb','10','--image-max-tokens','2048','--alias','deslinde-qwen-vl',
             '--no-webui','--jinja','-ngl','0' if a.cpu else str(a.gpu_layers)]
    if a.cpu:command+=['--device','none','--no-mmproj-offload']
    os.execv(str(binary),command)

if __name__=='__main__':main()
