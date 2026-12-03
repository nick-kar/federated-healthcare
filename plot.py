import json,sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
p=Path(sys.argv[1] if len(sys.argv)>1 else 'results/benchmark.json'); rows=json.loads(p.read_text())
for mode in sorted({r['mode'] for r in rows}):
    a=np.array([[h['auc'] for h in r['history']] for r in rows if r['mode']==mode]); x=np.arange(1,a.shape[1]+1); plt.plot(x,a.mean(0),label=mode); plt.fill_between(x,a.min(0),a.max(0),alpha=.12)
plt.xlabel('Round / centralized epoch block'); plt.ylabel('Held-out ROC-AUC'); plt.legend(); plt.tight_layout(); plt.savefig(p.with_suffix('.png'),dpi=180)
