# ═════════════ STAGE 0 · INSTALL nnU-Net v2 + TotalSegmentator (run first; a needed restart is detected) ═════════════
import subprocess, sys, importlib.metadata as md
def _ver(p):
    try: return md.version(p)
    except md.PackageNotFoundError: return None
_watch = ['numpy', 'torch', 'scipy', 'SimpleITK']
_before = {p: _ver(p) for p in _watch}
if _ver('nnunetv2') is None or _ver('TotalSegmentator') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'TotalSegmentator', 'nnunetv2'], check=True)
# Only an upgrade/downgrade of an already-installed package needs a restart; a newly added one does not.
_changed = {p: (_before[p], _ver(p)) for p in _watch if _before[p] is not None and _before[p] != _ver(p)}
if _changed:
    raise SystemExit(f'Core packages changed {_changed}: Runtime ▸ Restart session, then Run all (installation is then skipped).')
print('nnU-Net v2', _ver('nnunetv2'), '· TotalSegmentator', _ver('TotalSegmentator'))