"""python run_all.py  ->  train, report, dashboard and all 3D graphics"""
import subprocess
import sys

for script in ["run.py", "report.py", "dashboard.py", "viz.py", "viz_dark.py", "viz_chem.py"]:
    print(f"--- {script}", flush=True)
    subprocess.run([sys.executable, script], check=True)
