"""Publish / fetch the trained models on the Hugging Face Hub (they are too large for git).

    python scripts/hf_models.py upload   --org YOUR_ORG                 # dry run: lists what would be uploaded
    python scripts/hf_models.py upload   --org YOUR_ORG --yes           # uploads, private repositories (--public to publish)
    python scripts/hf_models.py download --org YOUR_ORG [--only byt5-augmented]   # into models/

The list of models is ``experiments/models.tsv``.  A model card with the results-table row is generated from ``results/`` and uploaded
as README.md; the models are released under CC BY-NC-SA 4.0 like the data.  Nothing is uploaded without ``--yes``.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LORA_FILES = ["adapter_config.json", "adapter_model.safetensors", "task.json", "tokenizer_config.json", "tokenizer.json",
              "added_tokens.json", "special_tokens_map.json", "spiece.model"]
RNN_FILES = ["best.pt", "average.pt"]


def read_models():
    with open(ROOT / "experiments" / "models.tsv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def card(model, row):
    return (f"---\nlicense: cc-by-nc-sa-4.0\ntags: [aljamiado, transliteration, {model['kind']}]\n---\n"
            f"# {model['hf_name']}\n\nTrained for *Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents*.\n"
            f"Code, data and replication: https://github.com/matgille/transaljamiado-acl (system id `{model['system_id']}`).\n\n"
            f"Out-of-domain test set (823 lines), CER {100 * float(row[3]):.1f} %, WER {100 * float(row[4]):.1f} % "
            f"(`results/tables/ood_table.tsv`).\n")


def plan(models_dir, org, only=None):
    """[(model row, local dir, [files], hf repo id)] for the models present in ``models_dir``."""
    table = {}
    with open(ROOT / "results" / "systems.tsv", encoding="utf-8") as handle:
        systems = {s["id"]: s["label"] for s in csv.DictReader(handle, delimiter="\t")}
    with open(ROOT / "results" / "tables" / "ood_table.tsv", encoding="utf-8") as handle:
        for line in handle.read().splitlines()[1:]:
            r = line.split("\t")
            if r[1] == "False" and r[2] == "False":
                table[r[0]] = r
    out = []
    for model in read_models():
        if only and model["local"] not in only:
            continue
        folder = Path(models_dir) / model["local"]
        names = RNN_FILES if model["kind"] == "rnn" else LORA_FILES
        files = [n for n in names if (folder / n).exists()]
        out.append((model, folder, files, f"{org}/{model['hf_name']}", table.get(systems.get(model["system_id"]))))
    return out


def upload(a):
    for model, folder, files, repo, row in plan(a.models, a.org, a.only):
        print(f"{repo}: {len(files)} files from {folder}" + ("" if files else "  (not trained here, skipped)"))
        for n in files:
            print(f"    {n}")
        if not a.yes or not files:
            continue
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, exist_ok=True, private=not a.public)
        for n in files:
            if n == "task.json":                           # make the dual-input flag explicit for adapters trained before it existed
                task = json.loads((folder / n).read_text())
                task.setdefault("draft", "dual" in model["local"])
                api.upload_file(path_or_fileobj=json.dumps(task).encode(), path_in_repo=n, repo_id=repo)
            else:
                api.upload_file(path_or_fileobj=str(folder / n), path_in_repo=n, repo_id=repo)
        if row:
            api.upload_file(path_or_fileobj=card(model, row).encode(), path_in_repo="README.md", repo_id=repo)
        print(f"    uploaded: https://huggingface.co/{repo}")
    if not a.yes:
        print("\ndry run: nothing uploaded (add --yes)")


def download(a):
    from huggingface_hub import snapshot_download
    for model in read_models():
        if a.only and model["local"] not in a.only:
            continue
        target = Path(a.models) / model["local"]
        snapshot_download(f"{a.org}/{model['hf_name']}", local_dir=str(target))
        print(f"{a.org}/{model['hf_name']} -> {target}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["upload", "download"])
    ap.add_argument("--org", required=True, help="Hugging Face user or organisation")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--only", nargs="*", help="local model names (experiments/models.tsv)")
    ap.add_argument("--yes", action="store_true", help="really upload")
    ap.add_argument("--public", action="store_true", help="create the repositories public (default: private)")
    a = ap.parse_args(argv)
    (upload if a.action == "upload" else download)(a)


if __name__ == "__main__":
    main()
