"""Create explicitly synthetic corpora for an isolated retraining demo."""
from itertools import product
from pathlib import Path
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original = args.out / "corpus.txt"
    shifted = args.out / "corpus_shifted.txt"
    if original.exists() or shifted.exists():
        raise FileExistsError("refusing to overwrite existing demo corpora")

    topics = ["request queue", "model registry", "tracing span", "latency histogram",
              "service gateway", "consumer offset", "batch scheduler", "memory budget"]
    verbs = ["records", "checks", "reports", "tracks", "measures", "labels", "reviews", "monitors"]
    original_lines = [f"A platform operator {verb} the {topic} during a routine service review."
                      for topic, verb in product(topics, verbs)]

    issues = ["a delayed order", "a billing question", "a missing receipt", "an account update",
              "a delivery estimate", "a return request", "a product question", "a subscription change"]
    actions = ["confirm the request", "review the details", "explain the next step", "check the account",
               "share a status update", "identify the issue", "offer a helpful response", "summarize the options"]
    shifted_train = [f"Synthetic support example: For {issue}, first {action} and respond clearly."
                     for issue, action in product(issues, actions)]
    shifted_holdout = [f"Synthetic support evaluation: To handle {issue}, carefully {action} before replying."
                       for issue, action in list(product(issues, actions))[:32]]
    original.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
    shifted.write_text("\n".join(shifted_train + shifted_holdout) + "\n", encoding="utf-8")
    (args.out / "SYNTHETIC_DATA_NOTICE.txt").write_text(
        "Generated synthetic demonstration text; not real customer data or business outcomes.\n", encoding="utf-8")
    print(json.dumps({"original_lines": len(original_lines), "shifted_train_lines": len(shifted_train),
                      "shifted_holdout_lines": len(shifted_holdout), "synthetic": True}))


if __name__ == "__main__":
    main()
