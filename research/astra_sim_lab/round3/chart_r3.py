"""Render D4/D5 figures from held blocks and the verified R2 replay."""
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import numpy as np


INK, MUTED, RULE = '#172c34', '#485c64', '#d7e1e3'
TEAL, BLUE, AMBER = '#007a71', '#32589b', '#99481c'
ARMS = ('full', 'no_mb', 'no_body', 'neither', 'rate')
NAMES = dict(full='SNN dual system', no_mb='No transition model', no_body='No plastic body',
             neither='Neither system', rate='Continuous dual system', r2='R2 archived body')


def el(g, tag, **attrs):
    return ET.SubElement(g, tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})


def label(g, x, y, val, size=15, color=INK, weight=400, anchor='start'):
    el(g, 'text', x=x, y=y, fill=color, font_size=size, font_weight=weight, text_anchor=anchor).text = str(val)


def line(g, x, y, xx, yy, color=RULE, width=1, **kw):
    return el(g, 'line', x1=x, y1=y, x2=xx, y2=yy, stroke=color, stroke_width=width, **kw)


def paper(width, height, title, caption):
    doc = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width=str(width), height=str(height),
                     viewBox=f'0 0 {width} {height}', role='img')
    el(doc, 'title').text = title; el(doc, 'desc').text = caption
    el(doc, 'rect', width=width, height=height, fill='white')
    g = el(doc, 'g', font_family='Arial, Helvetica, sans-serif')
    label(g, 34, 43, title, 28, weight=700); label(g, 35, 71, caption, 15, MUTED)
    line(g, 34, 92, width - 34, 92)
    return doc, g


def _emit(doc, dest):
    ET.indent(doc)
    ET.ElementTree(doc).write(dest, encoding='utf-8', xml_declaration=True)
    if ET.parse(dest).getroot().tag != '{http://www.w3.org/2000/svg}svg':
        raise ValueError('Invalid SVG')


def _counts(rows):
    a = [r['d4']['passed'] for r in rows]; b = [r['d5']['d5_pass'] for r in rows]
    return sum(a), sum(b), sum(x and y for x, y in zip(a, b))


def dissociation(data, dest):
    n = len(data['full'])
    doc, g = paper(1020, 646, 'Body and transition model: lesion outcomes',
                   f'Each entry counts successes among the same {n} held-out seed blocks. Joint = both tests passed in that block.')
    label(g, 34, 131, 'SNN factorial', 18, weight=700)
    label(g, 207, 131, 'PLASTIC BODY PRESENT', 14, BLUE, 700)
    label(g, 613, 131, 'PLASTIC BODY ERASED', 14, BLUE, 700)
    line(g, 34, 146, 986, 146); line(g, 34, 306, 986, 306); line(g, 34, 466, 986, 466)
    line(g, 181, 146, 181, 466); line(g, 586, 146, 586, 466)
    for y, label2 in ((183, 'available'), (343, 'disabled')):
        label(g, 35, y, 'Model', 19, weight=700); label(g, 35, y + 26, label2, 16, MUTED)
    colors = (TEAL, BLUE, AMBER)
    for arm, x, y in [('full', 207, 178), ('no_body', 613, 178), ('no_mb', 207, 338), ('neither', 613, 338)]:
        cell = el(g, 'g', id='condition-' + arm)
        label(cell, x, y, NAMES[arm], 19, weight=700)
        start, width = x + 64, 205
        for i, (name, color, count) in enumerate(zip(('D4', 'D5', 'Joint'), colors, _counts(data[arm]))):
            yy = y + 34 + 31 * i; label(cell, x, yy + 4, name, 15)
            el(cell, 'rect', x=start, y=yy-5, width=width, height=9, fill='#e9eeee')
            el(cell, 'rect', x=start, y=yy-5, width=f'{width*count/n:.2f}', height=9, fill=color)
            label(cell, start+width+15, yy+4, f'{count}/{n}', 15, color, 700)
    label(g, 34, 503, 'Continuous rate body + model', 19, weight=700)
    for i, (name, color, count) in enumerate(zip(('D4', 'D5', 'Joint'), colors, _counts(data['rate']))):
        label(g, 388+i*183, 503, f'{name}:  {count}/{n}', 17, color, 700)
    line(g, 34, 528, 986, 528)
    label(g, 34, 559, 'D4', 15, TEAL, 700)
    label(g, 69, 559, 'Real-block survival gain, cost-matched sham, and unpractised sequence devaluation all pass.')
    label(g, 34, 586, 'D5', 15, BLUE, 700)
    label(g, 69, 586, 'Directed 24 h retention and anonymous eight-way recognition pass with cold-start controls.')
    label(g, 34, 621, 'Source: held.json. Bars use the entire block denominator, including failures.', 13, MUTED)
    _emit(doc, dest)


def _ci(vec):
    v = np.asarray(vec, float)
    sample = np.random.default_rng(74229).choice(v, (8192, len(v)), replace=True).mean(1)
    return float(v.mean()), *np.quantile(sample, [.025, .975]).tolist()


def _limits(left, right, step):
    return min(0., step*math.floor(left/step)), max(step, step*math.ceil(right/step))


def _ticks(lim, step):
    low, high = lim
    while (high-low)/step > 6.01:
        step *= 2
    return np.arange(math.ceil((low-1e-8)/step)*step, high+1e-8, step)


def revaluation(data, old, dest):
    if not old['verified']:
        raise ValueError('R2 archival replay is unverified')
    doc, g = paper(1100, 580, 'What changes after passive devaluation?',
                   'Left: survival in the devalued world. Right: decrease in choice from the intact to the devalued world.')
    arms = ('r2', *ARMS)
    h = {a: _ci([r['d4']['devalued']['hvs'] for r in data[a]]) for a in ARMS}
    h['r2'] = _ci(old['per_block_devalued_hvs'])
    choices = {a: tuple(np.mean([r['d4'][k] for r in data[a]]) for k in ('seq_drop','init_drop')) for a in ARMS}
    choices['r2'] = (old['full_seq'] - old['devalued_seq'], old['full_init'] - old['devalued_init'])
    hl = _limits(0., max(z[2] for z in h.values()), .1)
    flat = [v for t in choices.values() for v in t]
    cl = _limits(min(flat), max(*flat, .2), .1)
    def xx(v, lim, start, length):
        return start + length*(v-lim[0])/(lim[1]-lim[0])
    hx = lambda v: xx(v, hl, 246, 218)
    cx = lambda v: xx(v, cl, 651, 239)
    label(g, 35, 130, 'Agent', 18, weight=700)
    label(g, 230, 130, 'Devalued HVS', 19, TEAL, 700)
    label(g, 230, 154, 'Mean and 95% block bootstrap interval', 13, MUTED)
    label(g, 633, 130, 'Choice decrease', 19, weight=700)
    label(g, 633, 154, 'Sequence', 13, BLUE, 700); label(g, 711, 154, '/ first action', 13, AMBER, 700)
    for lim, scale in [(hl, hx), (cl, cx)]:
        for v in _ticks(lim, .1):
            x = scale(v); line(g, x, 170, x, 451); label(g, x, 471, f'{v:.1f}'.replace('-0.0', '0.0'), 12, MUTED, anchor='middle')
    line(g, cx(.2), 170, cx(.2), 451, BLUE, 1, stroke_dasharray='5 4')
    for j, arm in enumerate(arms):
        yy = 192 + j*49
        row = el(g, 'g', id='arm-'+arm); label(row, 35, yy+5, NAMES[arm], 16, weight=600)
        m, lo, hi = h[arm]; line(row, hx(lo), yy, hx(hi), yy, TEAL, 2)
        for v in (lo, hi):
            line(row, hx(v), yy-4, hx(v), yy+4, TEAL, 1.5)
        el(row, 'circle', cx=hx(m), cy=yy, r=4.6, fill=TEAL); label(row, 490, yy+5, f'{m:.3f}', 15, TEAL, 700)
        a, b = choices[arm]
        line(row, cx(a), yy-4, cx(b), yy+5, '#8b9b9f', 1.4)
        el(row, 'circle', cx=cx(a), cy=yy-4, r=4.7, fill=BLUE)
        el(row, 'rect', x=cx(b)-3.8, y=yy+1.2, width=7.6, height=7.6, fill=AMBER)
        label(row, 918, yy+5, f'{a:.3f}', 15, BLUE, 700); label(row, 985, yy+5, f'{b:.3f}', 15, AMBER, 700)
    line(g, 34, 490, 1066, 490)
    label(g, 35, 518, 'Dashed line: 0.20 sequence-drop threshold. Both choice measures use matched, unrewarded probes.', 14, MUTED)
    label(g, 35, 545, 'R2 is the independent archived cohort. R3 arms reuse the same seed blocks, individuals and world tapes.', 14, MUTED)
    _emit(doc, dest)


def draw(result_dir):
    where = Path(result_dir); by = json.loads((where / 'held.json').read_text('utf-8'))
    old = json.loads((where / 'forage_r2_replay.json').read_text('utf-8'))
    seeds = [r['seed'] for r in by['full']]
    if not seeds or len(set(seeds)) != len(seeds) or any([r['seed'] for r in by[a]] != seeds for a in ARMS):
        raise ValueError('Unequal blocks across limbs of the factorial')
    p, q = where / 'dissociation.svg', where / 'd4_revaluation.svg'
    dissociation(by, p); revaluation(by, old, q)
    return [p, q]


if __name__ == '__main__':
    draw(Path(__file__).resolve().parent / 'results')
