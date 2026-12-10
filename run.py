import os,sys,runpy
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
app=Path(__file__).resolve().parent
sys.path.insert(0,str(app))
import cv2
cv2.setNumThreads(1)
args=sys.argv[1:]
if '--port' not in args:args+=['--port','8800']
sys.argv=[str(app/'serve_app.py'),*args]
runpy.run_path(str(app/'serve_app.py'),run_name='__main__')
