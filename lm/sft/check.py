"""Validate generated files, target spans and split isolation without printing text."""

import argparse
import json
from collections import Counter
from pathlib import Path

from prepare import EMAIL, SECRET, SPLITS, Orgu88V2, split_key, turns


def verify(folder):
    tok = Orgu88V2()
    report = json.loads((folder / "report.json").read_text())
    limit = report["limit"]
    groups = set()
    for split in SPLITS:
        stats = Counter()
        local = set()
        with (
            (folder / f"clean-{split}.jsonl").open() as clean,
            (folder / f"sft-{limit}-{split}.jsonl").open() as rows,
        ):
            row = next(rows, None)
            row = json.loads(row) if row else None
            for line, raw in enumerate(clean, 1):
                record = json.loads(raw)
                msgs = record["messages"]
                key, expected = split_key(msgs[1]["content"])
                assert expected == split and key not in groups
                local.add(key)
                stats["clean"] += 1
                for m in msgs:
                    content = m["content"]
                    assert "<think>" not in content and "</think>" not in content
                    assert "@" not in content or not EMAIL.search(content)
                    assert all(v == "[REDACTED]" for v in SECRET.findall(content))
                if not row or row["clean_line"] != line:
                    continue
                assert row["group"] == key
                ids, labels = row["input_ids"], row["labels"]
                assert (
                    len(ids) == len(labels) <= limit
                    and ids[0] == tok.bos
                    and labels[0] == -100
                )
                assert labels[-1] == tok.eos and all(0 <= i <= tok.eos for i in ids)
                # Each EOS must close exactly one assistant turn.
                ends = [i for i, x in enumerate(ids) if x == tok.eos]
                expected_turns = list(turns(msgs))
                assert len(ends) <= len(expected_turns)
                start = 0
                for end, (idx, calls, _) in zip(ends, expected_turns):
                    turn = msgs[idx]
                    muted = any(x.get("loss") is False for x in [turn, *calls])
                    if muted:
                        assert all(x == -100 for x in labels[start : end + 1])
                    else:
                        begin = next(
                            i for i in range(start, end + 1) if labels[i] != -100
                        )
                        assert (
                            begin > start
                            and labels[begin : end + 1] == ids[begin : end + 1]
                        )
                        answer = json.loads(tok.decode(ids[begin:end]))
                        want = {}
                        if turn["role"] == "assistant":
                            want["text"] = turn["content"]
                        if calls:
                            want["calls"] = [json.loads(c["content"]) for c in calls]
                            for c in want["calls"]:
                                assert (
                                    c["arguments"].get("dryRun") is not False
                                    and "confirmToken" not in c["arguments"]
                                )
                        assert answer == want
                        stats["supervised_turns"] += 1
                    start = end + 1
                stats["examples"] += 1
                stats["labels"] += len(labels) - labels.count(-100)
                stats["complete" if len(ends) == len(expected_turns) else "prefix"] += 1
                raw_row = next(rows, None)
                row = json.loads(raw_row) if raw_row else None
            assert row is None
        groups.update(local)
        assert all(
            stats[k] == report["splits"][split].get(k, 0)
            for k in (
                "clean",
                "complete",
                "prefix",
                "labels",
                "examples",
                "supervised_turns",
            )
        )
        print(limit, split, dict(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
