"""Conservative GPU/CPU split for 8GB VRAM; same context as the 4B pilot."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "modelos" / "qwen"
MODEL=ROOT/'Qwen3-VL-8B-Instruct'

def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true')
    p.add_argument('--port',type=int,default=18081);p.add_argument('--gpu-layers',type=int,default=24)
    a=p.parse_args()
    binary=ROOT/'Qwen3-VL-4B-Instruct/runtime/llama-b12977/llama-server'
    model=MODEL/'Qwen3VL-8B-Instruct-Q4_K_M.gguf';projector=MODEL/'mmproj-Qwen3VL-8B-Instruct-F16.gguf'
    for file in [binary,model,projector,MODEL/'manifest.json']:
        if not file.is_file():raise SystemExit('Missing: '+str(file))
    command=[str(binary),'-m',str(model),'--mmproj',str(projector),'--host','127.0.0.1','--port',str(a.port),
             '-c','8192','-np','1','-t','8','-tb','10','--image-max-tokens','2048','--alias','deslinde-qwen-vl',
             '--no-webui','--jinja','-ngl','0' if a.cpu else str(a.gpu_layers)]
    if a.cpu:command+=['--device','none','--no-mmproj-offload']
    os.execv(str(binary),command)

if __name__=='__main__':main()
