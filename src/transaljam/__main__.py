"""``python -m transaljam <command>``: one entry point for the evaluation commands and the training pipelines."""
import importlib
import sys

COMMANDS = {
    "transliterate": ("transaljam.annotate", "transliterate new text with a trained model (Hub name or local path; dual or not)"),
    "quantization": ("transaljam.quantization", "CER, size and speed of the models at lower precision"),
    "letter-cost": ("transaljam.letter_cost", "what a wrong letter costs in CER: the share of each letter in the error rate"),
    "variance": ("transaljam.variance", "mean and std of the error rates over the seeds of the same training"),
    "ablation": ("transaljam.ablation", "the error rate of a model trained on each set of the ablation of the augmentation"),
    "score": ("transaljam.score", "score all systems on the ground truth: the results table"),
    "arabic-report": ("transaljam.arabic_report", "CER on the Arabic passages against the aljamiado text"),
    "seq2seq": ("transaljam.seq2seq", "train / test ByT5 and mT5 (plain or with the rule-based draft)"),
    "rnn-train": ("transaljam.rnn.train", "train the byte RNN (single or dual input)"),
    "rnn-test": ("transaljam.rnn.test", "test a byte RNN checkpoint"),
    "track": ("transaljam.tracker", "live web page of the CER curves of training logs"),
    "code-switching": ("transaljam.code_switching", "code-switching detection evaluation of seq2seq adapters"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: python -m transaljam <command> [options]\n")
        for name, (_, doc) in COMMANDS.items():
            print(f"  {name:15s} {doc}")
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    module = importlib.import_module(COMMANDS[argv[0]][0])       # imported on demand: torch only when needed
    sys.argv = [f"python -m transaljam {argv[0]}"] + argv[1:]
    result = module.main(argv[1:]) if _takes_argv(module.main) else module.main()
    return result or 0


def _takes_argv(function):
    import inspect
    return len(inspect.signature(function).parameters) > 0


if __name__ == "__main__":
    sys.exit(main())
