"""Measured CPU package energy for the same tape with gated or mandatory cortex calls."""
import ctypes as ct
from ctypes import wintypes as wt
import os
from time import perf_counter

from experiments import Organism, chosen, np, save, trajectory
from stats_lab import paired


class Raw(ct.Structure):
    _fields_ = [('status', wt.DWORD),('timestamp',wt.FILETIME),('first',ct.c_int64),('second',ct.c_int64),('multi',wt.DWORD)]


class Meter:
    def __init__(self):
        self.dll=ct.WinDLL('pdh'); self.query=ct.c_void_p(); self.handle=ct.c_void_p()
        status=self.dll.PdhOpenQueryW(None,0,ct.byref(self.query)); self.check(status)
        code=self.dll.PdhAddEnglishCounterW(self.query,ct.c_wchar_p(r'\Energy Meter(RAPL_Package0_PKG)\Energy'),0,ct.byref(self.handle)); self.check(code)

    @staticmethod
    def check(status):
        if status:
            raise OSError(f'PDH status 0x{status & 0xffffffff:08x}')

    def read(self):
        self.check(self.dll.PdhCollectQueryData(self.query)); data=Raw()
        self.check(self.dll.PdhGetRawCounterValue(self.handle,None,ct.byref(data)))
        if data.status not in (0,1) or data.first <= 0:
            raise OSError(f'Invalid RAPL counter: {data.status}, {data.first}')
        return int(data.first)

    def close(self):
        self.dll.PdhCloseQuery(self.query)


def main():
    if os.name!='nt':
        save('energy.json',dict(available=False,reason='Windows PDH RAPL counter required')); return
    try:
        meter=Meter(); meter.read()
    except OSError as e:
        save('energy.json',dict(available=False,reason=str(e))); return
    version=chosen(); seeds=list(range(101,107)); runs=[]; repeats=64
    # The counter help for Energy Meter / Energy specifies picowatt-hours.
    joule_per_count=3.6e-9
    try:
        for seed in seeds:
            _,rows=trajectory(seed,'full',version)
            # Fresh agents per replay, prepared before opening the measurement interval.
            for force in ([False,True] if seed%2 else [True,False]):
                agents=[Organism(seed,'full',version) for _ in range(repeats)]; calls=0
                e0=meter.read(); t0=perf_counter()
                for a in agents:
                    for r in rows:
                        calls+=a.step(r['obs'],r['reward_in'],r['u'],force=force)['fire']
                e1=meter.read(); elapsed=perf_counter()-t0
                if e1<=e0: raise ValueError('Counter did not advance')
                runs.append(dict(seed=seed,force=force,windows=len(rows)*repeats,calls=int(calls),raw_start=e0,raw_end=e1,
                                 joules=(e1-e0)*joule_per_count,seconds=elapsed,mean_w=(e1-e0)*joule_per_count/elapsed))
            print('Energy pair complete:',seed,flush=True)
    finally:
        meter.close()
    g=[r for r in runs if not r['force']]; a=[r for r in runs if r['force']]
    ratios=[x['joules']/y['joules'] for x,y in zip(g,a)]
    save('energy.json',dict(available=True,counter=r'\Energy Meter(RAPL_Package0_PKG)\Energy',unit='pWh',joules_per_count=joule_per_count,
                            scope='Gross CPU package energy; unpaced paired same-input replay. Includes background work. No GPU or wall power.',
                            repeats=repeats,runs=runs,gate_over_forced_energy=sum(x['joules'] for x in g)/sum(x['joules'] for x in a),
                            gate_over_forced_time=sum(x['seconds'] for x in g)/sum(x['seconds'] for x in a),
                            gate_over_forced_calls=sum(x['calls'] for x in g)/sum(x['calls'] for x in a),
                            paired_relative_energy_change=paired(np.array(ratios)-1)))


if __name__=='__main__':
    main()
