"""Link an extra registered NpuBase primitive. Do not rewrite upstream sources."""
from pathlib import Path
import os,shlex,json,subprocess
root=Path(__file__).resolve().parent
sim=Path(os.environ.get("WAFER_SIM",root.parents[2]/"wafer-sim/upstream")).resolve()
build=sim/"build"
rows=json.loads((build/"compile_commands.json").read_text())
row=next(r for r in rows if r["file"].endswith("/base/npu_base.cpp"))
cmd=shlex.split(row["command"])
cmd[cmd.index("-o")+1]="tensor_event.o"
cmd[-1:]=["-x","c++",str(root/"exec14.h"),"-O1"]
subprocess.run(cmd,cwd=build,check=True)
link=shlex.split((build/"CMakeFiles/npusim.dir/link.txt").read_text())
link[link.index("-o")+1]="npusim-loofer"
link.insert(link.index("-o"),"tensor_event.o")
subprocess.run(link,cwd=build,check=True)
