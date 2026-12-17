# Fonction de génération du corpus d'entraînement
from pathlib import Path

import tqdm

from . import import_corpus, noise, transliterate        # run as: python -m aljamiagen.generate
from .augment import make_pair



def create_splits(corpus, split_ratio=0.99):
    train_size = int(len(corpus) * split_ratio)
    train_set = corpus[:train_size]
    test_set = corpus[train_size:]
    return train_set, test_set

def generate(tei_dir, out_dir="data/corpus", enrich=False, arabic=False, bare_arabic=0.1, seed=None):
    """``tei_dir``: the TEI edition (not shipped: see data/README.md).  enrich / arabic: augmentation of the data (see aljamiagen/augment);
    all off = the original pipeline.  Writes ``train.txt`` and ``test.txt`` (abjad<TAB>latin) in ``out_dir``."""
    rng = noise.make_rng(seed)
    augmented = enrich or arabic
    castilian_sentences = import_corpus.import_xml_to_dict(str(tei_dir))
    corpus = []
    for sentence in tqdm.tqdm(castilian_sentences[:300_000]):
        if augmented:
            latin, abjad = make_pair(sentence, enrich=enrich, arabic=arabic, bare_arabic=bare_arabic, seed=rng)
            noised = noise.noisify(latin, lambda _: abjad, seed=rng)
        else:
            noised = noise.noisify(sentence, transliterate.latin_to_abjad, seed=rng)
        if noised is None:
            continue
        if len(noised['osp'].encode('utf-8')) > 512 or len(noised['abj'].encode('utf-8')) > 512:
            continue
        corpus.append(noised)

    corpus = corpus[:100_000]
    splits = create_splits(corpus)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "train.txt", "w", encoding="utf-8") as f:
        for sentence in splits[0]:
            f.write(sentence['abj'] + "\t" + sentence['osp'] + "\n")
    with open(Path(out_dir) / "test.txt", "w", encoding="utf-8") as f:
        for sentence in splits[1]:
            f.write(sentence['abj'] + "\t" + sentence['osp'] + "\n")



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Generate the training corpus (python -m aljamiagen.generate)")
    parser.add_argument("--tei", required=True, help="directory of the TEI edition of the Castilian texts (not shipped)")
    parser.add_argument("--out", default="data/corpus", help="output directory (train.txt, test.txt)")
    parser.add_argument("--enrich", action="store_true", help="scribal letters in the Latin (ḏ ḍ ṭ ḥ ḫ ʿa q ī ō ū)")
    parser.add_argument("--arabic", action="store_true", help="Arabic passages with their transliteration between *...*")
    parser.add_argument("--bare-arabic", type=float, default=0.1, help="share of excerpts whose Arabic has no vowels")
    parser.add_argument("--seed", type=int, default=None)
    a = parser.parse_args()
    generate(a.tei, a.out, enrich=a.enrich, arabic=a.arabic, bare_arabic=a.bare_arabic, seed=a.seed)
