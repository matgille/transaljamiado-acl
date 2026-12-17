"""Publish / fetch the trained models on the Hugging Face Hub (they are too large for git).

One repository per model family, one sub-folder per variant:

    <org>/transaljamiado-byt5/{original,augmented,original-dual,augmented-dual}/
    <org>/transaljamiado-mt5/ ...        <org>/transaljamiado-rnn/ ...

    python scripts/hf_models.py upload   --org YOUR_ORG                 # dry run: lists what would be uploaded
    python scripts/hf_models.py upload   --org YOUR_ORG --yes           # uploads (public; --private for private repositories)
    python scripts/hf_models.py download --org YOUR_ORG [--only byt5-augmented]   # into models/<family>-<variant>/

The list of models is ``src/transaljam/models.tsv``.  Each repository gets a README.md (model card) listing its variants and their
results, generated from ``results/``.  The models are released under CC BY-NC-SA 4.0 like the data.  Nothing is uploaded without ``--yes``.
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
USAGE = {"lora": "python -m transaljam seq2seq test --adapter models/{local}",
         "rnn": "python -m transaljam rnn-test {dual}--weights models/{local}/best.pt"}


def read_models():
    with open(ROOT / "src" / "transaljam" / "models.tsv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def results():
    """{system id: (CER, WER)} of the main table (no purge, no diacritics)."""
    with open(ROOT / "results" / "systems.tsv", encoding="utf-8") as handle:
        labels = {s["id"]: s["label"] for s in csv.DictReader(handle, delimiter="\t")}
    table = {}
    with open(ROOT / "results" / "tables" / "ood_table.tsv", encoding="utf-8") as handle:
        for line in handle.read().splitlines()[1:]:
            r = line.split("\t")
            if r[1] == "False" and r[2] == "False":
                table[r[0]] = (float(r[3]), float(r[4]))
    return {i: table[label] for i, label in labels.items() if label in table}


def card(repo, models):
    family = models[0]["local"].split("-")[0]
    lines = ["---", "license: cc-by-nc-sa-4.0", f"tags: [aljamiado, transliteration, {models[0]['kind']}]", "---",
             f"# {repo}", "",
             "Trained for *Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents*.",
             "Code, data and replication: https://github.com/matgille/transaljamiado-acl", "",
             "One sub-folder per variant (`original` / `augmented` training data; `-dual` = the input is the Arabic line followed by the "
             "rule-based draft). Results on the 823-line out-of-domain test set, no diacritics:", "",
             "| Variant | CER % | WER % |", "|---|---|---|"]
    table = results()
    for m in models:
        cer, wer = table.get(m["system_id"], (float("nan"), float("nan")))
        lines.append(f"| `{m['variant']}` | {100 * cer:.1f} | {100 * wer:.1f} |")
    lines += ["", "```bash", "git clone https://github.com/matgille/transaljamiado-acl && cd transaljamiado-acl && pip install -e \".[ml,hub]\"",
              f"python scripts/hf_models.py download --org <org> --only {models[0]['local']}   # -> models/{models[0]['local']}", "```"]
    return "\n".join(lines) + "\n"


def plan(models_dir, org, only=None):
    """{hf repo id: [(model row, local dir, [files])]} for the models present in ``models_dir``."""
    out = {}
    for model in read_models():
        if only and model["local"] not in only:
            continue
        folder = Path(models_dir) / model["local"]
        names = RNN_FILES if model["kind"] == "rnn" else LORA_FILES
        out.setdefault(f"{org}/{model['hf_repo']}", []).append((model, folder, [n for n in names if (folder / n).exists()]))
    return out


def upload(a):
    for repo, items in plan(a.models, a.org, a.only).items():
        present = [i for i in items if i[2]]
        print(f"{repo}: {len(present)} variants")
        for model, folder, files in items:
            print(f"    {model['variant']}/  <- {folder}: " + (", ".join(files) if files else "(not trained here, skipped)"))
        if not a.yes or not present:
            continue
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, exist_ok=True, private=a.private)
        for model, folder, files in present:
            for n in files:
                where = f"{model['variant']}/{n}"
                if n == "task.json":                       # make the dual-input flag explicit for adapters trained before it existed
                    task = json.loads((folder / n).read_text())
                    task.setdefault("draft", "dual" in model["local"])
                    api.upload_file(path_or_fileobj=json.dumps(task).encode(), path_in_repo=where, repo_id=repo)
                else:
                    api.upload_file(path_or_fileobj=str(folder / n), path_in_repo=where, repo_id=repo)
        api.upload_file(path_or_fileobj=card(repo.split("/")[1], [i[0] for i in present]).encode(), path_in_repo="README.md", repo_id=repo)
        print(f"    uploaded: https://huggingface.co/{repo}")
    if not a.yes:
        print("\ndry run: nothing uploaded (add --yes)")


def download(a):
    from huggingface_hub import snapshot_download
    for model in read_models():
        if a.only and model["local"] not in a.only:
            continue
        repo, target = f"{a.org}/{model['hf_repo']}", Path(a.models) / model["local"]
        cache = snapshot_download(repo, allow_patterns=[f"{model['variant']}/*"], local_dir=str(Path(a.models) / ".hub" / model["hf_repo"]))
        source = Path(cache) / model["variant"]
        target.mkdir(parents=True, exist_ok=True)
        for f in source.iterdir():
            (target / f.name).write_bytes(f.read_bytes())
        print(f"{repo}/{model['variant']} -> {target}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["upload", "download"])
    ap.add_argument("--org", required=True, help="Hugging Face user or organisation")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--only", nargs="*", help="local model names (src/transaljam/models.tsv)")
    ap.add_argument("--yes", action="store_true", help="really upload")
    ap.add_argument("--private", action="store_true", help="create the repositories private (default: public)")
    a = ap.parse_args(argv)
    (upload if a.action == "upload" else download)(a)


if __name__ == "__main__":
    main()
