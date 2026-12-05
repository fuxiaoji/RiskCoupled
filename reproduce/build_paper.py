import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root=Path(__file__).resolve().parents[1]
local=root.parent/".tools"/"tectonic-0.17.0"/"tectonic.exe"
tectonic=os.environ.get("RISKCOUPLED_TECTONIC") or (str(local) if local.exists() else shutil.which("tectonic"))
if tectonic is None:
    raise SystemExit("Set RISKCOUPLED_TECTONIC or install Tectonic on PATH.")
bundle=os.environ.get("RISKCOUPLED_TECTONIC_BUNDLE")
tool_options=["-C","-c",bundle or "minimal"] if bundle or Path(tectonic).resolve()==local.resolve() else []

def build(name):
    with (root/"results"/f"{name}_build.log").open("wb") as log:
        subprocess.run([tectonic,*tool_options,"--keep-logs",name+".tex"],cwd=root/"manuscript",
                       check=True,stdout=log,stderr=subprocess.STDOUT)

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(build,("main","supplement")))
