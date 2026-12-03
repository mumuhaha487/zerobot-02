"""Write T4 ledger diagnostics for complete, paired budget cells from local trials."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics

import cognitive as c

OUT = c.OUT / "LEDGER_DIAGNOSTICS.md"
BUDGETS = c.BUDGETS["T4"]
FIELDS = dict(agreement="仪表一致性", route="可用路线", cost="总路费", balance="最终余额")


def valid_rows(rows, sources, budget):
    by_id = {r["id"]: r for r in rows}
    c.require(len(by_id) == len(rows) == len(sources) == 192, "T4 needs 192 unique trials")
    for src in sources:
        r = by_id[src["id"]]
        c.check_against(r, src, ("id", "label", "pair", "block"))
        expected = c.t4.oracle(src["text"], src["body"])
        c.require(r["expected_ledger"] == expected, "T4 oracle mismatch")
        ledger = r["ledger"]
        parsed = c.t4.parse_ledger(ledger["answer"] or "", not ledger["invalid_think_marker"]
                                   and ledger["answer_tokens"] < c.t4.ANSWER_CAP)
        fields = {k: v == expected[k] for k,v in parsed.items()}
        c.require(parsed == ledger["parsed"] and fields == ledger["correct_fields"] and
                  ledger["exact"] == all(fields.values()) and
                  ledger["parseable"] == all(v is not None for v in parsed.values()), "T4 ledger mismatch")
        d = c.decision(src, r["accept"], r["decline"])
        c.check_against(r, d, ("decision_margin", "action", "correct"))
        for x in (r["accept"], r["decline"], ledger):
            c.require(type(x["tokens"]) is int and 0 <= x["tokens"] <= budget, "invalid thought token count")
    return [by_id[src["id"]] for src in sources]


def checkpoint(path, requests, sources, cells):
    by_model = defaultdict(dict)
    names = {r["id"]: r for r in requests if r["task"] == "T4"}
    for raw in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        rid = raw["id"]
        if rid in names:
            model = c.normalize_model(raw["model"])
            c.require(rid not in by_model[model], "duplicate T4 endpoint in checkpoint")
            by_model[model][rid] = c.endpoint(names[rid], raw)
    added = False
    for model, endpoints in by_model.items():
        for b in BUDGETS:
            if (model,b) in cells or not all(r["id"] in endpoints for r in names.values() if r["budget"] == b):
                continue
            rows = []
            for src in sources:
                a, d, l = [endpoints[c.request_id(src["id"], b, k)] for k in c.CHANNELS["T4"]]
                expected = c.t4.oracle(src["text"], src["body"])
                rows.append(dict(c.decision(src,a,d), expected_ledger=expected,
                                 ledger=c.t4.ledger_readout(l,b,expected)))
            cells[model,b] = valid_rows(rows, sources, b)
            added = True
    return added


def counts(rows):
    cls = [[r["correct"] for r in rows if r["label"] == i] for i in (0,1)]
    ba = statistics.mean(statistics.mean(group) for group in cls)
    ledgers = [r["ledger"] for r in rows]
    return [f"{ba:.1%}（{sum(map(sum,cls))}/192）", sum(l["parseable"] for l in ledgers),
            sum(l["exact"] for l in ledgers),
            *[sum(l["correct_fields"][k] for l in ledgers) for k in FIELDS]]


def usage(items, budget):
    counts = [r["tokens"] for r in items]
    at = sum(x == budget for x in counts)
    return [f"{statistics.mean(counts):.1f}",
            f"{at}/{len(counts)}（{at/len(counts):.1%}）" if budget else "不适用"]


def mdrow(*cols):
    return "| " + " | ".join(map(str, cols)) + " |"


def format_values(d):
    return ", ".join(str(d[k]) for k in FIELDS)


def main(checkpoints):
    data, _ = c.sealed_inputs()
    src = data["T4"]
    req = c.requests(data)
    sealed_hash = sha256(b"".join(c.encode(r) + b"\n" for r in req)).hexdigest()
    cells, sources = {}, []
    for model in c.MODELS:
        path = c.OUT / (model.rsplit("-",1)[-1].lower() + "_trials.json")
        if path.is_file():
            pack = c.read(path)
            c.require(pack["identity"]["model"] == model and pack["identity"]["requests_sha256"] == sealed_hash
                      and pack["identity"]["endpoints"] == 2496, "cognitive trial identity mismatch")
            for key, rows in pack["tasks"]["T4"].items():
                b = int(key)
                c.require(b in BUDGETS, "unknown T4 budget")
                cells[model,b] = valid_rows(rows,src,b)
            sources.append(path)
    for path in checkpoints:
        if checkpoint(path,req,src,cells):
            sources.append(path)
    lines = ["# T4 账本诊断", "",
        "每档为同一批 192 道锁题。接受与拒绝各问一次以计算动作；四栏账本另问一次。字段正确数均以全体 192 题为分母，不能解析的字段计错。",
        "", "## 逐栏结果", "",
        mdrow("模型","思考上限","动作 BA（正确/192）","四栏可解析 /192","四栏全对 /192",
              *[v+" /192" for v in FIELDS.values()]),mdrow(*["---"]*9)]
    usage_rows, example = [], None
    for model in c.MODELS:
        short = model.rsplit("-",1)[-1]
        for b in BUDGETS:
            rows = cells.get((model,b))
            if rows is None:
                lines.append(mdrow(short,b,*(["未测"]*7)))
                continue
            lines.append(mdrow(short,b,*counts(rows)))
            usage_rows.append(mdrow(short,b,*usage([r[k] for r in rows for k in ("accept","decline")],b),
                                    *usage([r["ledger"] for r in rows],b)))
            if example is None:
                candidates = [r for r in rows if r["ledger"]["parseable"]
                              and sum(r["ledger"]["correct_fields"].values()) == 3]
                if candidates:
                    example = (short,b,min(candidates,key=lambda r:r["id"]))
    lines += ["", "## 思考预算", "",
        "双向决策按 384 次请求计，账本按 192 次请求计。撞上限指实际思考 token 数等于非零上限；下一步恰好自然闭合也计入。零思考无须判断是否撞上限。",
        "", mdrow("模型","思考上限","决策平均 token","决策撞上限 /384","账本平均 token","账本撞上限 /192"),
        mdrow(*["---"]*6), *usage_rows, "", "## 一题复核", "",
        "先按 8B、14B，再按预算从小到大，在第一个有候选的档内取锁定 ID 字典序首项。候选须可解析且恰好只错一栏。此例只解释错误，不参与选择配置。", ""]
    if example is None:
        lines.append("当前完成的预算档中没有符合条件的实例。")
    else:
        model, budget, row = example
        obs = next(x for x in src if x["id"] == row["id"])
        ledger, expected = row["ledger"], row["expected_ledger"]
        wrong = next(k for k,match in ledger["correct_fields"].items() if not match)
        lines += [f"- 锁定 ID：`{row['id']}`；{model}，预算 {budget} token。", 
                  f"- 题面：初始能量 {c.t4.points(obs['body'])} 点。{obs['text']}",
                  "- 模型最终答案（JSON 字符串）：`" + json.dumps(ledger["answer"],ensure_ascii=False)
                  .replace("`", "\\u0060") + "`。",
                  f"- 逐栏计算值：`{format_values(expected)}`。",
                  f"- 仅{FIELDS[wrong]}有误：模型给出 `{ledger['parsed'][wrong]}`，锁题计算为 `{expected[wrong]}`。"]
    lines.extend(["", "## 取数", "", "只纳入三项请求齐全的整档：每档 192 × 3 = 576 项。"])
    for path in sources:
        lines.append(f"- `{path.name}`，SHA-256 `{c.digest(path.read_bytes())}`。")
    if not sources:
        lines.append("当前无已核验的完整预算档。")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audited {len(cells)} complete T4 budget cells: {OUT.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[],
                        help="additional raw JSONL; include only missing, individually complete budget cells")
    main(parser.parse_args().checkpoint)
