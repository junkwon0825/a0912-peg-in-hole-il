"""Upload the final weights and training datasets to the Hugging Face Hub.

Nothing is sent unless --yes is given. Log in first yourself (`hf auth login`).

    python scripts/08_upload_hub.py                       # dry run: files, sizes, target repos
    python scripts/08_upload_hub.py --yes                 # upload (repos are created private)
    python scripts/08_upload_hub.py --yes --public        # create the repos as public
    python scripts/08_upload_hub.py --only act_best_v3 --yes
    python scripts/08_upload_hub.py --namespace my-org --yes

Targets (folder layout is kept, so `sha256sum -c SHA256SUMS` still works after download):
    act_best_v3   model    outputs/checkpoints/best_v3            ACT final (act_dart 160k)
    vla_100k      model    outputs/checkpoints/vla_keep/100000    SmolVLA 100k (used for the VLA test)
    peg           dataset  outputs/datasets/peg_in_hole           150 expert episodes (seed 0-149)
    peg_lang      dataset  outputs/datasets/peg_lang              100 language-conditioned episodes
    peg_dart      dataset  outputs/datasets/peg_in_hole_dart      (not in the default set) 300 episodes that trained best_v3
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETS = {
    "act_best_v3": ("model", "outputs/checkpoints/best_v3", "a0912-peg-in-hole-act"),
    "vla_100k": ("model", "outputs/checkpoints/vla_keep/100000", "a0912-peg-lang-smolvla-100k"),
    "peg": ("dataset", "outputs/datasets/peg_in_hole", "a0912-peg-in-hole"),
    "peg_lang": ("dataset", "outputs/datasets/peg_lang", "a0912-peg-lang"),
    "peg_dart": ("dataset", "outputs/datasets/peg_in_hole_dart", "a0912-peg-in-hole-dart"),
}
DEFAULT = ["act_best_v3", "vla_100k", "peg", "peg_lang"]
IGNORE = ["images/**", "**/__pycache__/**", "*.tmp", ".cache/**"]  # images/ is lerobot's empty temp folder


def files_of(folder: Path):
    out = []
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.is_file() and not rel.startswith("images/") and "__pycache__" not in rel and not rel.startswith(".cache/"):
            out.append(p)
    return out


def check_sums(folder: Path) -> bool:
    sums = folder / "SHA256SUMS"
    if not sums.exists():
        return True
    ok = True
    for line in sums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        h = hashlib.sha256()
        with open(folder / name, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            print(f"  SHA256 MISMATCH: {name}")
            ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(TARGETS), default=DEFAULT)
    ap.add_argument("--namespace", help="user or org on the Hub (default: the logged-in user)")
    ap.add_argument("--public", action="store_true", help="create new repos as public (default private)")
    ap.add_argument("--yes", action="store_true", help="actually upload; without it this is a dry run")
    args = ap.parse_args()

    total = 0
    plan = []
    for key in args.only:
        kind, rel, name = TARGETS[key]
        folder = ROOT / rel
        if not folder.is_dir():
            sys.exit(f"missing: {rel}")
        fs = files_of(folder)
        size = sum(p.stat().st_size for p in fs)
        total += size
        print(f"{key:12s} {kind:7s} {rel:40s} {len(fs):5d} files {size / 2**20:8.1f} MiB -> {name}")
        if not check_sums(folder):
            sys.exit(f"{rel}: SHA256SUMS check failed, not uploading")
        plan.append((kind, folder, name))
    print(f"total {total / 2**20:.1f} MiB")

    if not args.yes:
        print("dry run: nothing uploaded (add --yes to upload)")
        return

    from huggingface_hub import HfApi
    api = HfApi()
    ns = args.namespace or api.whoami()["name"]  # fails here if not logged in
    for kind, folder, name in plan:
        repo_id = f"{ns}/{name}"
        api.create_repo(repo_id, repo_type=kind, private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type=kind, folder_path=str(folder),
                          ignore_patterns=IGNORE, commit_message=f"upload {folder.relative_to(ROOT)}")
        print(f"uploaded {folder.relative_to(ROOT)} -> https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo_id}")


if __name__ == "__main__":
    main()
