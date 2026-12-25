"""Download pinned research releases, verify archives, and stage models for Xcode."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RELEASES = [
    ('blood-pilot-2026-09-16', 'sentinel-blood-research-2026-09-16.zip',
     'e5e46b4984bed56986076aafc632f4bf802b0481cdc842143d8220bcd8ae208d',
     'SENTINEL-Blood-W8.mlpackage', 'Blood.mlpackage'),
    ('posture-pilot-2026-09-18', 'sentinel-posture-research-2026-09-18.zip',
     '2d3faf119d3ddfbca183b8aecaf5e7fab379b3bcf0d684b2aa35eb9b4253647c',
     'SENTINEL-posture-fp32.mlpackage', 'Posture.mlpackage'),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archives', type=Path, help='Directory of existing release ZIPs (no download)')
    args = parser.parse_args()
    cache = ROOT / '.downloads'; cache.mkdir(exist_ok=True)
    models = ROOT / 'Models'; models.mkdir(exist_ok=True)
    for tag, name, digest, source, target in RELEASES:
        archive = (args.archives or cache) / name
        if not archive.exists():
            if args.archives: raise FileNotFoundError(archive)
            url = f'https://github.com/sentinel-triage/sentinel-mlx/releases/download/{tag}/{name}'
            partial = archive.with_suffix('.partial')
            urllib.request.urlretrieve(url, partial)
            partial.replace(archive)
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Archive integrity check failed: {name}')
        with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as z:
            # Reject paths escaping the temporary directory, even in pinned archives.
            for member in z.infolist():
                path = (Path(folder) / member.filename).resolve()
                if not path.is_relative_to(Path(folder).resolve()): raise ValueError('Unsafe ZIP path')
            z.extractall(folder)
            matches = list(Path(folder).rglob(source))
            if len(matches) != 1: raise ValueError(f'Expected one {source}')
            destination = models / target
            if destination.exists(): shutil.rmtree(destination)
            shutil.copytree(matches[0], destination)
        print(f'Verified and staged {target}')

if __name__ == '__main__': main()
