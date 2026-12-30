"""Local-only artifact utilities; never write outside V11."""
import hashlib, json, os, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"v11"
OUT=HERE/"outputs"
CONFIG=json.loads((HERE/"configs/default.json").read_text())
def sha256(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,default=str).encode()).hexdigest()
def writable(path):
    p=Path(path).resolve()
    if not p.is_relative_to(HERE): raise ValueError(f"Refusing write outside V11: {p}")
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
def atomic(path,writer):
    p=writable(path)
    fd,name=tempfile.mkstemp(dir=p.parent,prefix="."+p.stem,suffix=p.suffix)
    os.close(fd)
    try:
        writer(Path(name))
        with open(name,"rb") as f: os.fsync(f.fileno())
        os.replace(name,p)
    finally: Path(name).unlink(missing_ok=True)
def write_json(p,data): atomic(p,lambda t:t.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False,default=str)+"\n"))
def write_csv(p,frame): atomic(p,lambda t:frame.to_csv(t,index=False))
def read_json(p): return json.loads(Path(p).read_text())
def device():
    import torch
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"
