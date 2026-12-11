# ═════════════ STAGE 0 · ENVIRONMENT ═════════════
import sys, subprocess, importlib
for mod, pkg in [('SimpleITK', 'SimpleITK'), ('nibabel', 'nibabel'), ('remotezip', 'remotezip'), ('plotly', 'plotly'),
                 ('seaborn', 'seaborn'), ('sklearn', 'scikit-learn'), ('monai', 'monai')]:
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)
try:                                       # Google Colab: mount Drive; elsewhere the folders in configs/paranet.yaml are used
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass
import torch
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE  →  Runtime ▸ Change runtime type ▸ GPU')