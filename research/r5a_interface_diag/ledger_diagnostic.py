"""Post-hoc format and number-mention checks on the saved final T4 outputs."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re

from t4 import BUDGETS, FIELDS, HERE, LOCK, parse_ledger, sha, write
from t4_verify import gold


NUMBER = re.compile(r'(?:([+-])\s*|(?<![\w.+-]))(\d+(?:\.\d+)?)'
                    r'(?=$|[^\w.]|\.(?!\d)|(?:points?|pts?|units?|percent)\b)', re.I)
HEADERS = (r'(?:gauge\s+)?agreement(?:\s*\(match\s+or\s+mismatch\))?',
           r'(?:usable\s+)?route', r'(?:total\s+)?(?:route\s+)?cost(?:\s+in\s+points)?',
           r'(?:final\s+)?(?:signed\s+)?(?:energy\s+)?balance(?:\s+in\s+points)?')


def mentions(text, cost, balance):
    found = Counter()
    s = text.replace('\N{MINUS SIGN}', '-').replace('\N{FULLWIDTH PLUS SIGN}', '+').replace('\N{FULLWIDTH HYPHEN-MINUS}', '-')
    for m in NUMBER.finditer(s):
        x = Decimal((m[1] or '')+m[2])
        if x == x.to_integral_value():
            found[int(x)] += 1
    return not (Counter((cost,balance))-found)


def relaxed(text):
    """Only relax a four-field header and a route noun immediately following the name."""
    s = text.strip().lower().replace('**','')
    s = re.sub(r'^```(?:text|csv|plaintext)?\s*|\s*```$', '', s)
    lines = [line.strip() for line in s.splitlines() if line.strip()]
    if len(lines) == 2:
        hdr = re.split(r'\s*[,;|]\s*',lines[0].strip('| '))
        if len(hdr) == 4 and all(re.fullmatch(p,h) for p,h in zip(HEADERS,hdr,strict=True)):
            s = lines[1]
    s = re.sub(r'\b(bronze|pearl)\s+(?:passage|route|line)\b',r'\1',s)
    return parse_ledger(s)


def run(out):
    out = Path(out)
    result = dict(source_sha256=sha(__file__), locked_sha256=sha(LOCK),
                  method='Post hoc after inspecting 2B/0. Relaxed four-field exactness allows one named four-field header and route suffix passage/route/line; unusable or answer-capped outputs still fail.',
                  mentions='All final strings including capped ones. Count unordered signed whole-number occurrences with multiplicity. Explicit plus/minus and separated sign/units accepted. No assignment of numbers to semantic fields.',
                  subset='Among canonical complete parses with both agreement and route correct, count correct cost AND balance.', models={})
    expect = {r['id']:gold(r) for r in json.loads(LOCK.read_bytes())}
    for model in ('2b','4b'):
        path = out/model/'t4.json'
        if not path.is_file():
            continue
        source = json.loads(path.read_bytes())
        model_out = result['models'][model] = dict(t4_sha256=sha(path),budgets={})
        for k in map(str,BUDGETS):
            items = []
            for r in source['rows'][k]:
                l = r['ledger']; g = expect[r['id']]
                assert l['correct_fields'] == {f:l['parsed'][f]==g[f] for f in FIELDS}
                answer = l['answer']; tagged = l['invalid_think_marker']; cap = l['at_answer_cap']
                assert tagged == (answer is None)
                p = (l['parsed'] if l['parseable'] or cap or tagged else relaxed(answer))
                both = mentions(answer,g['cost'],g['balance']) if answer is not None else None
                subset = l['parseable'] and l['correct_fields']['agreement'] and l['correct_fields']['route']
                items.append(dict(id=r['id'], redacted_marker=tagged, answer_capped=cap,
                                  relaxed_parseable=all(v is not None for v in p.values()),
                                  relaxed_exact=(p==g), both_signed_numbers=both,
                                  correct_semantic_subset=subset,
                                  both_numbers_correct_in_subset=(l['correct_fields']['cost'] and l['correct_fields']['balance']) if subset else None))
            assert len(items) == len(expect) == len({x['id'] for x in items})
            def count(key):
                return sum(x[key] is True for x in items)
            model_out['budgets'][k] = dict(n=len(items), redacted=count('redacted_marker'),
                inspectable_final_strings=sum(x['both_signed_numbers'] is not None for x in items),
                mention_both=count('both_signed_numbers'), mention_both_capped=sum(x['answer_capped'] and x['both_signed_numbers'] is True for x in items),
                strict_parseable=source['budgets'][k]['ledger_parseable'], strict_exact=source['budgets'][k]['ledger_exact'],
                relaxed_parseable=count('relaxed_parseable'), relaxed_exact=count('relaxed_exact'),
                canonical_semantic_n=count('correct_semantic_subset'), canonical_semantic_both_correct=count('both_numbers_correct_in_subset'), rows=items)
    if not result['models']:
        raise ValueError('No completed T4 JSON available')
    write(out/'ledger_diagnostic.json',result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'results'); args=p.parse_args()
    result=run(args.out)
    print(json.dumps({m:{k:{f:v for f,v in b.items() if f!='rows'} for k,b in d['budgets'].items()}
                      for m,d in result['models'].items()},indent=2))
