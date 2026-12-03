"""Seed-aligned descriptive summaries and the prespecified eight-test family."""
import numpy as np

from stat_r3 import holm, independent_ci, summary


MODES = ('full', 'no_mb', 'no_body', 'neither', 'rate')


def _keyed(rows):
    keyed = {int(r['seed']): r for r in rows}
    if not rows or len(keyed) != len(rows):
        raise ValueError('expected one nonempty row per unique seed')
    return keyed


def _describe(values):
    usable = [v for v in values if v is not None]
    if not usable:
        return dict(n=0, mean=None, sd=None, ci95=[None,None], missing=len(values))
    s = summary(usable)
    return {**{k:s[k] for k in ('n','mean','sd','ci95')}, 'missing':len(values)-len(usable)}


def _measures(row):
    d4, d5, d1 = row['d4'], row['d5'], row['d1']
    f, d = d4['full'], d4['devalued']
    out = dict(hvs=f['hvs'], blocked_hvs=d4['blocked']['hvs'], sham_hvs=d4['sham']['hvs'], deval_hvs=d['hvs'],
               seq=f['seq'], seq_deval=d['seq'], init=f['init'], init_deval=d['init'],
               init_probability=f['init_probability'], init_probability_deval=d['init_probability'],
               terminal_before=f['terminal_before'], terminal_intact=f['terminal_value'], terminal_devalued=d['terminal_value'])
    out.update({k:d4[k] for k in ('gain','placebo','seq_drop','init_drop','init_probability_drop')})
    out.update({k:d5[k] for k in ('d_train','d24','retention','id8','label_shuffle','same_history_error',
               'sham_mad','restore_original_mad','erase_baseline_mad','d_1h_intact','lesion_gallery_d_train')})
    out.update(matched_id8=d5['matched_lesion_id8'], gentle_contact=d5['eco_means'][0], trap_contact=d5['eco_means'][1],
               sleep_min_fuel=min(d5['sleep']['energy_24h']), sleep_mean_loss=float(np.mean(d5['sleep']['metabolic_loss'])))
    for n in (4,16,64):
        out['finite'+str(n)] = d5['finite_action_id8'][str(n)]['mean']
    for group in ('cross','within'):
        sg = d5['surgeries'][group]
        out[group+'_d0'] = sg['d0']
        out[group+'_rescue'] = sg['rescue']
        for what, v in sg['transfer'].items():
            out[group+'_'+what+'_transfer'] = v
    for x in ('fast','slow','long','off_fast','off_slow','static_fast','static_slow'):
        out[x+'_area'], out[x+'_signed'] = d1[x+'_area'], d1[x+'_signed']
    for x in ('pulse_washout_ms','neutral_washout_ms','neutral_residual_3200ms'):
        out[x] = d1[x]
    return out


def _gates(row):
    d4, d5, d1 = row['d4'], row['d5'], row['d1']
    passed = bool(d4['passed'])
    first = d4['init_probability_drop'] >= .20
    d15, d45 = d5['d1_branch'] and d1['loop_pass'] and d5['d5_pass'], passed and d5['d5_pass']
    if d15 != row['d15'] or d45 != row['d45']:
        raise ValueError('joint pass flag disagrees with its component gates')
    cross, within = (d5['surgeries'][k]['passes'] for k in ('cross','within'))
    return dict(d4=passed, gain=d4['gain']>=.08, sham=abs(d4['placebo'])<=.03, seq=d4['seq_drop']>=.20,
                first=first, d4_strict=passed and first, d5=d5['d5_pass'], branch=d5['d1_branch'],
                loop=d1['loop_pass'], d15=d15, d45=d45, all=passed and d15, long=d1['beyond_simple_lag'],
                cross_ws=cross, within_ws=within, d15_cross=d15 and cross, d15_both=d15 and cross and within)


def analyze(raw, literal, diagnostics):
    """Summarize per-seed results; all within-R3 contrasts pair rows by the declared seed."""
    if set(raw)!=set(MODES):
        raise ValueError('five experimental arms required')
    keyed = {a:_keyed(raw[a]) for a in MODES}
    seeds = sorted(keyed['full'])
    if any(sorted(z)!=seeds for z in keyed.values()):
        raise ValueError('different seed blocks across arms')
    dx = _keyed(diagnostics)
    if sorted(dx)!=seeds:
        raise ValueError('surprise control missing paired seed blocks')
    arms, vectors = {}, {}
    for arm in MODES:
        rows = [keyed[arm][s] for s in seeds]
        for r in rows:
            if any(int(r[k]['seed'])!=r['seed'] for k in ('d4','d5','d1')):
                raise ValueError('nested row assigned to wrong seed')
        values, passes = list(map(_measures,rows)), list(map(_gates,rows))
        by_measure = {k:[v[k] for v in values] for k in values[0]}
        vectors[arm] = by_measure
        arms[arm] = dict(n=len(rows), counts={k:sum(int(z[k]) for z in passes) for k in passes[0]},
                         metrics={k:_describe(v) for k,v in by_measure.items()},
                         training_deaths=sum(int(r['d5']['training']['deaths']) for r in rows),
                         sleep_deaths=sum(int(r['d5']['sleep']['deaths']) for r in rows))

    def v(arm,key):
        return np.asarray(vectors[arm][key], dtype=float)
    def interaction(key):
        return v('full',key)-v('no_mb',key)-v('no_body',key)+v('neither',key)

    hypotheses = dict(sequence_drop=v('full','seq_drop'), init_drop=v('full','init_probability_drop'),
        full_minus_block=v('full','gain'), deval_rescue_vs_no_mb=v('full','deval_hvs')-v('no_mb','deval_hvs'),
        selective_D4=v('no_body','seq_drop')-v('no_mb','seq_drop'),
        selective_D5=v('no_mb','id8')-v('no_body','id8'), interaction_D4=interaction('seq_drop'),
        interaction_D5=interaction('id8'))
    tests = {k:summary(x) for k,x in hypotheses.items()}
    adjusted = holm({k:s['p_signflip'] for k,s in tests.items()})
    for k,s in tests.items():
        s['p_holm'] = adjusted[k]

    diag = [dx[s] for s in seeds]
    delta = lambda k:[r['sham_surprise'][k]-r['devalued'][k] for r in diag]
    same_surprise = dict(seq_drop=_describe(delta('seq')), init_probability_drop=_describe(delta('init_probability')),
        sampled_init_drop=_describe(delta('init')), max_mismatch_error=max(r['max_mismatch_error'] for r in diag),
        first_gate_rate_difference=_describe(delta('first_gate_rate')), first_backup_rate_difference=_describe(delta('first_backup_rate')),
        sham_value=_describe([r['sham_surprise']['target_value'] for r in diag]),
        devalued_value=_describe([r['devalued']['target_value'] for r in diag]))
    continuous = {k:_describe(v('rate',k)-v('full',k)) for k in ('hvs','blocked_hvs','deval_hvs','gain','seq_drop',
                  'init_probability_drop','d_train','d24','id8','matched_id8','finite4','finite16','finite64','fast_area','slow_area','long_area')}
    for name in ('d4','d5','d15','d45','all'):
        a, b = ([int(_gates(keyed[arm][s])[name]) for s in seeds] for arm in ('rate','full'))
        continuous[name+'_pass_fraction'] = _describe(np.subtract(a,b))
    archive = literal['per_block_devalued_hvs']
    if set(seeds) & set(literal['seeds']):
        raise ValueError('independent archive interval requested for overlapping seed labels')
    vs_archive = independent_ci(v('full','deval_hvs'),archive)
    vs_archive.update(metric='deval_hvs', r3_full_mean=float(v('full','deval_hvs').mean()),
                      archive_mean=float(np.mean(archive)))
    return dict(seeds=seeds, arms=arms, tests=tests, positive_value_vs_devalued_same_surprise=same_surprise,
                continuous_minus_full=continuous, vs_archive=vs_archive)
