"""Fetch a deterministic, small set of ESC-50 clips for evaluation only."""
import argparse, csv, hashlib, json
from pathlib import Path
import subprocess

def urlretrieve(url, destination):
    tmp = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "45", "-o", str(tmp), url], check=True)
    tmp.replace(destination)

p=argparse.ArgumentParser()
p.add_argument("directory",type=Path)
args=p.parse_args()
root=args.directory
root.mkdir(parents=True,exist_ok=True)
base="https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
meta=root/"esc50.csv"
if not meta.exists():
    urlretrieve(base+"/meta/esc50.csv",meta)
rows=list(csv.DictReader(meta.open()))
categories=["rain","wind","engine","keyboard_typing","vacuum_cleaner","washing_machine"]
selected={}
used=set()
for category in categories:
    entries=[]
    for row in sorted(rows,key=lambda r:r["filename"]):
        if row["fold"]!="5" or row["category"]!=category or row["src_file"] in used:
            continue
        filename=row["filename"]
        target=root/filename
        if not target.exists():
            urlretrieve(base+"/audio/"+filename,target)
        entries.append({"filename":filename,"freesound_id":row["src_file"],
                        "sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
        used.add(row["src_file"])
        if len(entries)==2:
            break
    assert len(entries)==2,category
    selected[category]=entries
(root/"selection.json").write_text(json.dumps(selected,indent=2))
print(json.dumps(selected,indent=2))
