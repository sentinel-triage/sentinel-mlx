"""Upload a built SENTINEL dataset release to Hugging Face, in two deliberate steps.

    # 1. Upload to a PRIVATE dataset repository (only you can see it). Prints the plan unless --confirm.
    python training/datasets/push_to_hub.py upload --folder runs/datasets/sentinel-bench --repo USER/sentinel-bench --confirm

    # 2. After checking the page, make it PUBLIC with access requests reviewed by you.
    python training/datasets/push_to_hub.py publish --repo USER/sentinel-bench --confirm

Log in first with `hf auth login` (your token, typed by you). Nothing is sent without --confirm.
"""
import argparse
from pathlib import Path
import sys

REQUIRED = ('README.md', 'LICENSE.md', 'checksums.sha256')


def check_folder(folder):
    missing = [name for name in REQUIRED if not (folder/name).exists()]
    if missing:
        raise SystemExit(f'{folder} is not a built release: missing {missing}')
    text = (folder/'README.md').read_text()
    if 'extra_gated_fields' not in text or 'license: other' not in text:
        raise SystemExit('README.md has no access-request form or license header; refusing to upload')
    if 'Status: planned' in text:
        raise SystemExit('this card describes a dataset that has not been collected; refusing to upload')
    files = [p for p in folder.rglob('*') if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    u = sub.add_parser('upload'); u.add_argument('--folder', type=Path, required=True)
    u.add_argument('--repo', required=True); u.add_argument('--confirm', action='store_true')
    g = sub.add_parser('publish'); g.add_argument('--repo', required=True); g.add_argument('--confirm', action='store_true')
    a = p.parse_args()
    if a.command == 'upload':
        count, size = check_folder(a.folder)
        print(f'plan: create private dataset repo {a.repo} and upload {count} files, {size/1e6:.1f} MB')
    else:
        print(f'plan: make {a.repo} public with manual approval of access requests')
    if not a.confirm:
        print('nothing sent; add --confirm to do it')
        return
    from huggingface_hub import HfApi
    api = HfApi()
    print('logged in as', api.whoami()['name'])
    if a.command == 'upload':
        api.create_repo(a.repo, repo_type='dataset', private=True, exist_ok=True)
        api.upload_folder(repo_id=a.repo, repo_type='dataset', folder_path=a.folder,
                          commit_message=f'Upload {a.folder.name}')
        print(f'uploaded; review https://huggingface.co/datasets/{a.repo} before publishing')
    else:
        api.update_repo_settings(a.repo, repo_type='dataset', gated='manual')
        api.update_repo_settings(a.repo, repo_type='dataset', private=False)
        print(f'public with reviewed access requests: https://huggingface.co/datasets/{a.repo}')


if __name__ == '__main__':
    sys.exit(main())
