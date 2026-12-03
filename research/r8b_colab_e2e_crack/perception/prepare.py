"""Prepare a train-only payload, label-free inference requests and a local-only answer key."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R5 = HERE.parents[1] / 'r5b_unified_organism'
sys.path.insert(0, str(R5))
from stage2_diagnostic import items
from supplement import probe
from lock_protocol import verify_lock
import run_stage2_gpu as native


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode())


def rows(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes(b''.join((json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n').encode() for r in data))


class Capture(native.FrozenBridge):
    def _read(self, question, n):
        self.question = question
        return [0.] * n


def main():
    lock = verify_lock()
    probe.seal()
    source = R5 / 'world_locked'
    audit = json.loads((source/'audit.json').read_bytes())
    zero = ['cross_split_content_wordform_overlap', 'cross_split_entity_overlap', 'cross_split_frame_overlap',
            'cross_split_function_skeleton_overlap', 'cross_split_sentence_or_message_overlap']
    assert all(audit[x] == 0 for x in zero) and sha(source/'observations.jsonl') == audit['observations_sha256']
    assert sha(R5/'stage2_diagnostic/items.py') == 'b917d51cc6fc2dedc74f3462fce8e23dbe9d5aec780689d253ba47938e0bf1c7'
    # The fitting file's only inputs are primary atomic TRAIN rows, never the diagnostic inventory.
    atomic = [json.loads(line) for line in (source/'observations.jsonl').read_bytes().splitlines()]
    train, groups = [], []
    for r in atomic:
        if r['split'] != 'train':
            continue
        y = {'scene':0, 'clue':2-r['sign'], 'social':4-r['sign']}[r['kind']]
        frame = (r['block'] % 12 + r['visit'] + (3 if r['kind']=='clue' else 0)) % 12
        train.append({'text':r['text'], 'y':y})
        groups.append(frame)
    assert Counter(r['y'] for r in train) == dict.fromkeys(range(5), 96) and len({r['text'] for r in train})==480
    # Take out whole primary frames (and both polarities), stratified within every class.
    valid = [i for i, g in enumerate(groups) if g in (1, 5, 9)]
    fit = [i for i, g in enumerate(groups) if g not in (1, 5, 9)]
    assert len(fit)==360 and len(valid)==120 and Counter(train[i]['y'] for i in valid)==dict.fromkeys(range(5),24)
    inv = [r for r in items.inventory() if r['split']=='holdout' or r['kind']!='appraisal']
    assert len(inv)==1752 and {r['text'] for r in inv if r['split']=='train'}=={r['text'] for r in train}
    short = {probe.texts(b)['appraisal'] for b in range(24)}
    b = Capture(None)
    senses, actions = [], []
    for r in inv:
        text, key, kind = r['text'], r['text_sha256'], r['kind']
        senses.append({'text':text, 'text_sha256':key})
        if kind=='appraisal' and text not in short:
            continue
        allowed = (0,1) if kind in ('social','appraisal') else (0,1,2)
        horizon = 1 if kind=='clue' else 2
        b.action_probs_at(text,allowed,horizon)
        actions.append({'text_sha256':key,'prompt':b.question,'allowed':allowed,'horizon':horizon})
    assert len(actions)==1740
    paths = [HERE/'fit_input'/name for name in ('train.jsonl','split.json','senses.json')]
    rows(paths[0],train)
    dump(paths[1],dict(fit=fit,validate=valid))
    dump(paths[2],list(native.SENSES))
    blind = [HERE/'blind_input'/name for name in ('sense_requests.jsonl','action_requests.jsonl')]
    rows(blind[0],senses)
    rows(blind[1],actions)
    key = HERE/'local_only'/'answers.jsonl'
    rows(key,inv)
    audit_out = dict(primary_lock=lock, atomic_source_sha256=audit['observations_sha256'], zero_overlap={k:audit[k] for k in zero},
                     train_classes=dict(Counter(r['y'] for r in train)), train_schema=['text','y'], fit_n=len(fit), validate_n=len(valid),
                     grouping='disjoint primary frame per kind; social proposal is a secondary, crossed clause', validation_primary_frames=[1,5,9],
                     blind={'development_atoms':480,'holdout_primary':1248,'holdout_appraisals_both_polarities':24,'stateless_questions':len(actions)},
                     sha256={p.relative_to(HERE).as_posix():sha(p) for p in paths+blind+[key]})
    dump(HERE/'input_audit.json',audit_out)
    print(json.dumps({k:audit_out[k] for k in ['fit_n','validate_n','blind']},sort_keys=True))


if __name__=='__main__':
    main()
