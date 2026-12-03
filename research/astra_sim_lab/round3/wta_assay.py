"""Paired current clamps on the restored bodies and their common four-port circuit."""
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np


CURRENTS = np.linspace(-1.6, 1.6, 17)
MASK = np.array([True, True, False, False])
PRECONDITION_MS = 2000
LONG_MS = 3200
PULSE = 8.0
TIMES_MS = (0, 25, 50, 75, 100, 150, 200, 300, 500, 800, 1600, 3200)


def _clone(cold, arm):
    b = cold.take(np.arange(cold.n))
    mode_result = b.mode(arm)
    if hasattr(mode_result, 'choose_probs'):
        b = mode_result
    b.freeze()
    b.fast_reset()
    return b


class _Clamp:
    def __init__(self, b):
        from brain import FEATURES
        self.b = b
        self.s = np.full(b.n, 5, dtype=int)
        self.price = np.zeros((b.n, 4))
        self.offset = np.zeros_like(self.price)
        self.sensory = np.broadcast_to(.80 * FEATURES[5] + .20 * FEATURES[6], (b.n, 8)).copy()

    def read(self, current, ms):
        # Specified current is the physical port 1 minus port 0 logit difference.
        self.offset[:, 0], self.offset[:, 1] = -.5 * current, .5 * current
        q = self.b.choose_probs(self.s, self.price, mask=MASK, sensory=self.sensory,
                                offset=self.offset, duration_ms=ms)
        return q[:, 1].copy()


def _sweep(cold, arm, ms, feedback_off=False):
    b = _clone(cold, arm)
    if feedback_off:
        b.strength = 0.
    c = _Clamp(b)
    c.read(CURRENTS[0], PRECONDITION_MS)
    up = np.stack([c.read(v, ms) for v in CURRENTS])
    down = np.stack([c.read(v, ms) for v in CURRENTS[::-1]])[::-1]
    return up, down


def _static(cold, arm, ms):
    # Independent quiet starts, same clamp duration. The second permutation
    # is evaluated from its own clone, with the actual recurrent circuit on.
    result = []
    for curr in (CURRENTS, CURRENTS[::-1]):
        b = _clone(cold, arm)
        c = _Clamp(b)
        ys = []
        for val in curr:
            b.fast_reset()
            ys.append(c.read(val, ms))
        result.append(np.stack(ys))
    return result[0], result[1][::-1]


def _wash(cold, arm, clamp):
    traces = []
    for polarity in (-1, 1):
        c = _Clamp(_clone(cold, arm))
        c.read(polarity * PULSE, PRECONDITION_MS)
        prev = 0
        row = []
        for t in TIMES_MS:
            c.read(clamp, t - prev)
            # A strong current can saturate the output before the circuit washes out.
            # Read both histories at the same neutral input without advancing time.
            row.append(c.read(0., 0.))
            prev = t
        traces.append(np.stack(row))
    return np.abs(traces[1] - traces[0])


def _areas(up, down):
    delta = down - up
    # Equal spacing: trapezoidal integral divided by total sampled width.
    def integral(v):
        return ((v[:-1] + v[1:]) * .5).mean(axis=(0, 2))
    return integral(np.abs(delta)), integral(delta)


def assess_d1(cold, seeds, arm):
    """Return one paired record per independent block of 8+8 restored bodies."""
    seeds = list(seeds)
    if not seeds or cold.n != 16 * len(seeds):
        raise ValueError('D1 requires 16 restored individuals per seed')
    rows = [dict(seed=int(seed), arm=arm, currents=CURRENTS.tolist(), curves={}) for seed in seeds]
    series = {'fast': _sweep(cold, arm, 200), 'slow': _sweep(cold, arm, 400),
              'long': _sweep(cold, arm, LONG_MS),
              'static_fast': _static(cold, arm, 200), 'static_slow': _static(cold, arm, 400),
              'off_fast': _sweep(cold, arm, 200, True), 'off_slow': _sweep(cold, arm, 400, True)}
    for label, pair in series.items():
        u, d = (v.reshape(len(CURRENTS), len(seeds), 16) for v in pair)
        a, s = _areas(u, d)
        for i, r in enumerate(rows):
            r[label + '_area'], r[label + '_signed'] = float(a[i]), float(s[i])
            r['curves'][label] = dict(up=u[:, i].mean(axis=1).tolist(), down=d[:, i].mean(axis=1).tolist())
            if label == 'slow':
                r['curves']['slow_by_ecology'] = [
                    dict(up=u[:, i, sl].mean(axis=1).tolist(), down=d[:, i, sl].mean(axis=1).tolist())
                    for sl in (slice(0, 8), slice(8, 16))]
    # For washout use a shared neutral afferent input and a separately reported
    # shared strongly positive pulse. Opposite histories start on the same bodies.
    gap0 = _wash(cold, arm, 0.).reshape(len(TIMES_MS), len(seeds), 16)
    gap8 = _wash(cold, arm, PULSE).reshape(len(TIMES_MS), len(seeds), 16)
    for i, r in enumerate(rows):
        r['dwell_ms'] = dict(fast=200, slow=400, long=LONG_MS)
        r['speed_units_per_s'] = dict(fast=1., slow=.5, long=.0625)
        r['wash_times_ms'] = list(TIMES_MS)
        r['neutral_washout_gap'] = gap0[:, i].mean(axis=1).tolist()
        r['pulse_washout_gap'] = gap8[:, i].max(axis=1).tolist()
        r['neutral_residual_3200ms'] = r['neutral_washout_gap'][-1]
        for key, gaps in [('pulse_washout_ms', gap8[:, i]), ('neutral_washout_ms', gap0[:, i])]:
            r[key] = next((t for j, t in enumerate(TIMES_MS) if np.all(gaps[j:] <= .01)), None)
        # down - up is positive for contact-positive current in this circuit.
        r['loop_gates'] = dict(fast=r['fast_area'] >= .05, slow=r['slow_area'] >= .05,
                               oriented=r['fast_signed'] > 0 and r['slow_signed'] > 0,
                               static=max(r['static_fast_area'], r['static_slow_area']) <= 1e-10)
        r['loop_pass'] = all(r['loop_gates'].values())
        r['beyond_simple_lag'] = bool(r['long_area'] >= .05 and r['long_signed'] > 0
                                      and max(r['off_fast_area'], r['off_slow_area']) < .05)
    return rows


def wta_fig(records, path):
    """Plot paired trajectories of one arm, using all supplied blocks for it."""
    records = list(records)
    preferred = next((r['arm'] for r in records if str(r['arm']).lower() in
                      ('full', 'full_snn', 'full_dual', 'snn_full', 'snn+mb')), records[0]['arm'])
    rows = [r for r in records if r['arm'] == preferred]
    xs = np.array(rows[0]['currents'])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="486" viewBox="0 0 1040 486">',
           '<rect width="1040" height="486" fill="white"/><g font-family="Arial,sans-serif" fill="#172827">']
    def text(x, y, s, size=15, extra=''):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{escape(str(s))}</text>')
    def line(x1, y1, x2, y2, col, width=1, dash=''):
        svg.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{col}" stroke-width="{width}" {dash}/>')
    text(32, 37, 'D1 | Same restored individuals, opposite current sweeps', 24, 'font-weight="700"')
    text(32, 64, f'{preferred}   /   {len(rows)} seed blocks   /   16 bodies per block', 15)
    for x, key, cap in ((65, 'fast', 'Fast: 200 ms / level'), (569, 'slow', 'Slow: 400 ms / level')):
        w, y, h = 410, 127, 247
        text(x, y - 22, cap, 18, 'font-weight="600"')
        area = np.mean([r[key + '_area'] for r in rows])
        text(x + 260, y - 22, f'|area| = {area:.4f}', 16)
        for tick in (0, .25, .5, .75, 1):
            yy = y + h * (1 - tick)
            line(x, yy, x + w, yy, '#dce6e5')
            text(x - 8, yy + 5, f'{tick:.2f}', 13, 'text-anchor="end"')
        for tick in (-1.6, -.8, 0, .8, 1.6):
            xx = x + w * (tick - xs[0]) / (xs[-1] - xs[0])
            text(xx, y + h + 19, f'{tick:g}', 13, 'text-anchor="middle"')
        def curve(label, dirn, color, dash=''):
            v = np.mean([r['curves'][label][dirn] for r in rows], axis=0)
            point = ' '.join(f'{x + w*(val-xs[0])/(xs[-1]-xs[0]):.2f},{y + h*(1-q):.2f}' for val, q in zip(xs, v))
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{point}" {dash}/>')
        curve('static_' + key, 'up', '#88918f', 'stroke-dasharray="5,5"')
        curve(key, 'up', '#236a9c')
        curve(key, 'down', '#b04e36')
        text(x + w / 2, y + h + 45, 'Contact minus avoid input (logit units)', 15, 'text-anchor="middle"')
    text(34, 121, 'P(contact)', 12, 'text-anchor="middle"')
    for start, color, name, dashed in ((75, '#236a9c', 'Ascending', False), (264, '#b04e36', 'Descending', False),
                                        (475, '#88918f', 'Static: independent starts, same dwell', True)):
        line(start, 451, start + 34, 451, color, 3, 'stroke-dasharray="5,5"' if dashed else '')
        text(start + 44, 456, name)
    svg.append('</g></svg>')
    Path(path).write_text('\n'.join(svg), encoding='utf-8')
