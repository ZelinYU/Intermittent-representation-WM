"""Figure 1: verbal working memory. Public inputs: figure1_psth.npz and figure1_tuning.npz (no pickle)."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter1d

REGIONS = ('uAHL', 'uAHR', 'uPHL', 'uPHR', 'uECL', 'uECR', 'uAL', 'uAR')
LOADS, FILTER_TRIALS = (4, 6, 8), (12, 6, 6)
PHASES = {'Fixation': (-6, -5), 'Encoding': (-5, -3),
          'Maintenance': (-3, 0), 'Probe': (0, 2)}
REGION_ORDER, COLORS = ('EC', 'HPC', 'AMY'), ('#236975', '#941834')
DATA = 'figure1_data.npz'


# ---------- Private: one-time dataset extraction/export ----------
def area_to_family(area):
    a = re.sub(r'^[UM]', '', str(area).upper())
    return next((r for r, keys in [('HPC', ('AHL','AHR','PHL','PHR')),
                                   ('EC', ('ECL','ECR')), ('AMY', ('AL','AR'))]
                 if any(k in a for k in keys)), 'Unknown')


def extract_spike_times(file_path, regions=REGIONS):
    import h5py  # Not required to reproduce figures from the NPZ
    out, sid = {s: [] for s in LOADS}, Path(file_path).stem
    tp, dp = 'metadata/Session/sections/Trial properties/sections', f'data/{sid}/data_arrays'
    with h5py.File(file_path, 'r') as f:
        trials, data = list(f[tp]), f[dp]
        def key(u, a, tr): return f'Spike_Times_Unit_{u}_{a}_{tr}'
        order = []
        for tr in trials:
            for k in data:
                p = k.split('_')
                if 'Spike_Times_Unit' in k and tr in k and len(p) >= 6 and p[4] in regions:
                    if key(p[3], '_'.join(p[4:6]), tr) in data:
                        order.append((k, p[3], '_'.join(p[4:6]), p[4]))
            if order: break
        order.sort()
        if not order: return out, []
        for tr in trials:
            p = f'{tp}/{tr}/properties/Set size'
            if p not in f: continue
            ss = int(f[p][()]['value'][0])
            if ss in out:
                out[ss].append([data[key(u,a,tr)]['data'][()] if key(u,a,tr) in data
                                else np.empty(0) for _,u,a,_ in order])
    return out, [a for _,_,_,a in order]


def make_fr(trials, n_neurons, edges, bin_size=0.025, sigma=4):
    raw = np.array([[np.histogram(tr[n], bins=edges)[0] / bin_size for tr in trials]
                    for n in range(n_neurons)])
    return raw, gaussian_filter1d(raw, sigma=sigma, axis=2)


def export_data(folder, output=DATA, region_file='neuron_regions.npy',
                bin_size=0.025, sigma=4, fr_thr=0.5, filter_trials=FILTER_TRIALS):
    """Save only FRs and phase spike counts needed by Fig. 1; original region labels required."""
    edges = np.arange(-6, 2, bin_size)  # Original 319 bins for 25 ms
    t = (edges[:-1] + edges[1:]) / 2
    baseline = (t >= -6) & (t < -5)
    names, sizes, arrays = [], [], {}
    files = sorted(Path(folder).glob('Data_Subject_*_Session_*.h5'))
    if not files: raise FileNotFoundError(f'No HDF5 sessions in {folder}')
    for fp in files:
        spikes, areas = extract_spike_times(fp)
        trials = [spikes[s] for s in LOADS]
        if not areas or any(len(tr) < n for tr,n in zip(trials,filter_trials)): continue
        N = len(areas)
        raw, sm = zip(*(make_fr(tr,N,edges,bin_size,sigma) for tr in trials))
        keep = np.concatenate([x[:, :n] for x,n in zip(raw,filter_trials)], axis=1).mean((1,2)) >= fr_thr
        idx, prefix = np.flatnonzero(keep), f's{len(names):03d}_'
        if not len(idx): continue
        names.append(fp.stem); sizes.append(len(idx))
        arrays[prefix+'areas'] = np.asarray(areas, dtype=str)[keep]
        for ss, x, tr in zip(LOADS, sm, trials):
            x = x[keep]
            arrays[prefix+f'X{ss}_bc'] = (x - x[:,:,baseline].mean((1,2))[:,None,None]).astype(np.float32)
            arrays[prefix+f'C{ss}'] = np.array([
                [[np.count_nonzero((r[n] >= a) & (r[n] < b)) for a,b in PHASES.values()]
                 for r in tr] for n in idx], dtype=np.int32)
        print(f'{fp.stem}: {N} -> {len(idx)} neurons')
    if not names: raise ValueError('No sessions passed inclusion criteria')
    # Use the author-provided anatomical labels, in the original pooled neuron order.
    regions = np.load(region_file, allow_pickle=False).astype(str)
    if regions.shape != (sum(sizes),): raise ValueError('Region labels do not match the pooled neuron count')
    if not np.isin(regions, REGION_ORDER).all():
        raise ValueError('Expected EC/HPC/AMY in the original neuron_regions.npy')
    for i, r in enumerate(np.split(regions, np.cumsum(sizes)[:-1])):
        arrays[f's{i:03d}_regions'] = r
    np.savez_compressed(output, schema_version=1, sessions=np.asarray(names), t_centers=t.astype(np.float32),
                        phase_names=np.asarray(list(PHASES)), phase_bounds=np.asarray(list(PHASES.values())),
                        bin_size=bin_size, sigma=sigma, fr_thr=fr_thr, filter_trials=filter_trials, **arrays)
    print(f'Saved {output}: {len(names)} sessions, {sum(sizes)} neurons')


# ---------- Public: load the single NPZ ----------
def load_data(path=DATA):
    """Return time, phase metadata and a session-indexed dictionary of numeric arrays."""
    with np.load(path, allow_pickle=False) as f:
        if int(f['schema_version']) != 1: raise ValueError('Unsupported Figure 1 schema')
        t = f['t_centers']
        phases = dict(zip(f['phase_names'].tolist(), map(tuple, f['phase_bounds'])))
        sessions = {}
        for i, name in enumerate(f['sessions']):
            p = f's{i:03d}_'
            s = {k: f[p+k] for k in ('areas','regions',*(f'X{ss}_bc' for ss in LOADS),*(f'C{ss}' for ss in LOADS))}
            N = len(s['regions'])
            for ss in LOADS:
                x, c = s[f'X{ss}_bc'], s[f'C{ss}']
                if x.ndim != 3 or x.shape[0] != N or x.shape[2] != len(t) or c.shape != (*x.shape[:2],len(phases)):
                    raise ValueError(f'Inconsistent arrays: {name}, set {ss}')
            sessions[str(name)] = s
    return {'t_centers': t, 'phases': phases, 'sessions': sessions}


# ---------- Independent inputs from the original notebooks ----------
def save_psth_data(session_data, t_centers, path='figure1_psth.npz'):
    """Save the exact session_data used in the original PSTH notebook."""
    out = dict(sessions=np.asarray(list(session_data), dtype=str), t_centers=np.asarray(t_centers))
    for i, s in enumerate(session_data.values()):
        p = f's{i:03d}_'
        out[p+'areas'] = np.asarray(s['neuron_areas'], dtype=str)
        for ss in LOADS: out[p+f'X{ss}_bc'] = np.asarray(s[f'X{ss}_bc'])
    np.savez_compressed(path, **out)


def load_psth_data(path='figure1_psth.npz'):
    with np.load(path, allow_pickle=False) as f:
        return dict(t_centers=f['t_centers'], sessions={
            str(name): {k: f[f's{i:03d}_'+k] for k in ('areas', *(f'X{ss}_bc' for ss in LOADS))}
            for i, name in enumerate(f['sessions'])})


def save_tuning_data(pooled_spike_times, pooled_labels, neuron_regions,
                     path='figure1_tuning.npz', phases=PHASES):
    """Export phase counts and the original binary labels, preserving neuron/trial order."""
    labels = [np.asarray(y, dtype=int) for y in pooled_labels]
    regions = np.asarray(neuron_regions, dtype=str)
    if not (len(pooled_spike_times)==len(labels)==len(regions)):
        raise ValueError('Tuning neuron counts do not match')
    if any(len(sp)!=len(y) or set(y)!={0,1} for sp,y in zip(pooled_spike_times,labels)):
        raise ValueError('Each tuning neuron must have matching spike trials and binary load labels')
    counts = np.array([[np.count_nonzero((np.asarray(spk)>=a)&(np.asarray(spk)<b))
                        for a,b in phases.values()]
                       for trials in pooled_spike_times for spk in trials], dtype=np.int32)
    offsets = np.r_[0,np.cumsum([len(y) for y in labels])]
    np.savez_compressed(path, counts=counts, labels=np.concatenate(labels), offsets=offsets,
                        regions=regions, phase_names=np.asarray(list(phases)),
                        phase_bounds=np.asarray(list(phases.values())))


def load_tuning_data(path='figure1_tuning.npz'):
    with np.load(path, allow_pickle=False) as f:
        return dict(phases=dict(zip(f['phase_names'].tolist(),map(tuple,f['phase_bounds']))),
                    **{k:f[k] for k in ('counts','labels','offsets','regions')})


def _tuning_neurons(D):
    if 'offsets' in D:
        for a,b,rg in zip(D['offsets'][:-1],D['offsets'][1:],D['regions']):
            yield D['counts'][a:b], D['labels'][a:b], rg
    else:  # compatibility with the earlier combined input
        for s in D['sessions'].values():
            low,high = low_high(s,'C','')
            y = np.r_[np.zeros(low.shape[1],int),np.ones(high.shape[1],int)]
            for l,h,rg in zip(low,high,s['regions']):
                yield np.concatenate([l,h],axis=0), y, rg


# ---------- PSTHs ----------
def low_high(s, key='X', suffix='_bc'):
    return s[f'{key}4{suffix}'], np.concatenate([s[f'{key}6{suffix}'],s[f'{key}8{suffix}']], axis=1)


def population_psth(D):
    pairs = [tuple(x.mean(axis=1) for x in low_high(s)) for s in D['sessions'].values()]
    return tuple(np.concatenate(x,axis=0) for x in zip(*pairs))


def bootstrap_psth(low, high, n_boot=1000, seed=0):
    """Paired neuron bootstrap, pointwise 95% CI. Batch to avoid large temporary arrays."""
    idx = np.random.default_rng(seed).integers(0,len(low),size=(n_boot,len(low)))
    diff = low-high
    boot = np.concatenate([diff[i].mean(axis=1) for i in np.array_split(idx,max(1,(n_boot+31)//32))])
    lo, hi = np.percentile(boot,[2.5,97.5],axis=0)
    return lo, hi, (lo > 0) | (hi < 0)


def plot_psth(t_centers, low, high, title='', labels=('Low load','High load'), sig=None, ax=None):
    t = t_centers + 3
    fig, ax = plt.subplots(figsize=(8,4)) if ax is None else (ax.figure,ax)
    for x,c,label in zip((low,high),COLORS,labels):
        m = x.mean(axis=0)
        sem = x.std(axis=0,ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.full_like(m,np.nan)
        ax.plot(t,m,color=c,lw=2,label=label)
        ax.fill_between(t,m-sem,m+sem,color=c,alpha=.25,linewidth=0)
    if sig is None: ax.axhline(0,color='gray',ls='--',lw=.8)
    for boundary in (-2,0,3): ax.axvline(boundary,color='k',lw=1 if sig is None else 1.5)
    handles, _ = ax.get_legend_handles_labels()
    if sig is not None:
        a,b = ax.get_ylim(); dy = b-a
        ax.fill_between(t,b-.04*dy,b-.02*dy,where=sig,color='.25',step='mid')
        handles.append(Patch(color='.25',label='95% CI')); ax.set_xlim(-3,5)
    ax.set(xlabel='Time from maintenance onset (s)',ylabel='Baseline-corrected firing rate (Hz)',title=title)
    ax.legend(handles=handles,frameon=False); ax.tick_params(direction='in')
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig,ax


def plot_population(D, bootstrap=True, n_boot=1000, seed=0):
    low,high = population_psth(D)
    sig = bootstrap_psth(low,high,n_boot,seed)[2] if bootstrap else None
    return plot_psth(D['t_centers'],low,high,f'All neurons (N={len(low)})',sig=sig)


def plot_session_psths(D, output='all_session_PSTHs.pdf', show=False):
    with PdfPages(output) as pdf:
        for name,s in D['sessions'].items():
            low,high = low_high(s)
            labs = (f'Low load (Set 4, n={low.shape[1]})',f'High load (Set 6+8, n={high.shape[1]})')
            fig,_ = plot_psth(D['t_centers'],low.mean(1),high.mean(1),f'{name} (N={len(low)} neurons)',labs)
            pdf.savefig(fig,bbox_inches='tight')
            if show: plt.show()
            plt.close(fig)


def plot_single_neurons(D, session='Subject_02_Session_05',
                        output='Subject02_Session05_single_neuron_PSTHs.pdf', show=False):
    name = next(k for k in D['sessions'] if session in k)
    s = D['sessions'][name]; low,high = low_high(s)
    with PdfPages(output) as pdf:
        for i,(l,h,a) in enumerate(zip(low,high,s['areas']),1):
            fig,_ = plot_psth(D['t_centers'],l,h,f'{name} | Neuron {i}/{len(low)} | {a}',
                               ('Low load (Set 4)','High load (Set 6+8)'))
            pdf.savefig(fig,bbox_inches='tight')
            if show: plt.show()
            plt.close(fig)


# ---------- Load tuning: same log rate-ratio and permutation null ----------
def glm_load_tuning_pooled(D, n_perm=10000, alpha=.05, seed=0, regions_order=REGION_ORDER):
    rng = np.random.default_rng(seed)
    rows, nulls = [], []
    for n,(counts,y,region) in enumerate(_tuning_neurons(D)):
        counts = counts.astype(float)
        yp = np.array([rng.permutation(y) for _ in range(n_perm)])
        lm,hm = yp==0,yp==1
        for j,phase in enumerate(D['phases']):
            c = counts[:,j]
            beta = np.log((c[y==1].mean()+1e-10)/(c[y==0].mean()+1e-10))
            bn = np.log(((hm*c).sum(1)/hm.sum(1)+1e-10)/((lm*c).sum(1)/lm.sum(1)+1e-10))
            thr = np.quantile(np.abs(bn),1-alpha); tuned = abs(beta)>thr
            rows.append((n,region,phase,beta,thr,tuned,tuned and beta>0,tuned and beta<0))
            nulls.append(bn)
    dn = pd.DataFrame(rows,columns=['neuron','region','phase','beta','threshold','tuned','high_tuned','low_tuned'])
    bn = np.asarray(nulls)
    fractions, samples, summary, ps = [], {}, [], []
    for ph in D['phases']:
        for rg in regions_order:
            d = dn[(dn.phase==ph)&(dn.region==rg)]; N = len(d)
            pos,neg = int(d.high_tuned.sum()),int(d.low_tuned.sum())
            fp,fn = pos/max(N,1),neg/max(N,1)
            fractions.append((ph,rg,N,fp,fn,pos+neg))
            z = (np.abs(bn[d.index])>d.threshold.to_numpy()[:,None]).mean(0) if N else np.array([])
            samples[ph,rg] = z
            if N:
                p = empirical_p_vs_null(fp+fn,z)
                summary.append((ph,rg,z.mean())); ps.append((ph,rg,fp+fn,p,p))
    return (dn,bn,pd.DataFrame(fractions,columns=['phase','region','N_ok','frac_pos','frac_neg','tuned_total']),
            samples,pd.DataFrame(summary,columns=['phase','region','chance_mean']),
            pd.DataFrame(ps,columns=['phase','region','obs','p_empirical','q_fdr']))


def empirical_p_vs_null(obs, null):
    z = np.asarray(null,float); z = z[np.isfinite(z)]
    return (1+np.sum(z>=obs))/(len(z)+1) if len(z) else np.nan


def plot_region_phase_two_color(df_frac, regions_order=REGION_ORDER, phases_order=tuple(PHASES),
                                colors=None, figsize=(7.8,3.2), savepath=None):
    colors = colors or {'pos':'#27ae82','neg':'#d75c2d'}
    fig,axs = plt.subplots(1,len(phases_order),figsize=figsize,dpi=200,sharey=True)
    axs = np.atleast_1d(axs); x = np.arange(len(regions_order))
    for i,(ax,ph) in enumerate(zip(axs,phases_order)):
        d = df_frac[df_frac.phase==ph].set_index('region').reindex(regions_order).fillna(0)
        ax.bar(x,d.frac_neg,.65,color=colors['neg'],label='Low > High')
        ax.bar(x,d.frac_pos,.65,bottom=d.frac_neg,color=colors['pos'],label='High > Low')
        ax.set(title=ph,xticks=x,xticklabels=['ENT' if r=='EC' else r for r in regions_order],
               ylim=(0,.2),yticks=np.linspace(0,.2,5),yticklabels=['0','5','10','15','20'])
        ax.set_ylabel('Tuned neurons (%)' if i==0 else '')
        for sp in ('top','right'): ax.spines[sp].set_visible(False)
        ax.grid(axis='y',alpha=.2); ax.tick_params(direction='in')
    axs[-1].legend(frameon=False,loc='upper right'); fig.tight_layout()
    if savepath: fig.savefig(savepath,dpi=300,bbox_inches='tight')
    return fig,axs


def add_dashed_chance(axs, df_null, regions_order=REGION_ORDER, phases_order=tuple(PHASES)):
    for ax,ph in zip(axs,phases_order):
        d = df_null[df_null.phase==ph].set_index('region').reindex(regions_order)
        for x,v in enumerate(d.chance_mean):
            if np.isfinite(v): ax.hlines(v,x-.325,x+.325,colors='k',linestyles=(0,(5,3)),linewidth=1.4)


def add_star_annotations_fdr(axs, df_frac, null_dict, regions_order=REGION_ORDER,
                             phases_order=tuple(PHASES), alpha=.05, uncorrected_phase=None):
    """Default reproduces the original Fixation-inclusive BH correction (12 tests)."""
    rows = []
    for ph in phases_order:
        d = df_frac[df_frac.phase==ph].set_index('region').reindex(regions_order)
        for rg in regions_order:
            obs = d.loc[rg,'frac_pos']+d.loc[rg,'frac_neg']
            p = empirical_p_vs_null(obs,null_dict.get((ph,rg),[]))
            rows.append((ph,rg,obs,p))
    stats = pd.DataFrame(rows,columns=['phase','region','obs','p_raw'])
    valid = stats.p_raw.notna() & (stats.phase!=uncorrected_phase)
    stats['q_fdr'] = np.nan
    p = stats.loc[valid,'p_raw'].to_numpy(); order = np.argsort(p)
    if len(p):
        q = np.empty_like(p); q[order] = np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
        stats.loc[valid,'q_fdr'] = q
    stats['reject_fdr'] = stats.q_fdr<=alpha
    print(f'BH-FDR across {valid.sum()} tests' + (f'; {uncorrected_phase} uncorrected' if uncorrected_phase else ''))
    print(stats.to_string(index=False))
    for ax,ph in zip(axs,phases_order):
        a,b = ax.get_ylim(); pad = .015*(b-a)
        for x,rg in enumerate(regions_order):
            r = stats[(stats.phase==ph)&(stats.region==rg)].iloc[0]
            p = r.p_raw if ph==uncorrected_phase else r.q_fdr
            star = '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ''
            if star: ax.text(x,min(r.obs+pad,b-pad),star,ha='center',va='bottom',fontsize=10,weight='bold')
    return stats


def plot_tuning(df_frac, df_null_sum, null_samples, uncorrected_phase=None, savepath=None):
    fig,axs = plot_region_phase_two_color(df_frac)
    add_dashed_chance(axs,df_null_sum)
    stats = add_star_annotations_fdr(axs,df_frac,null_samples,uncorrected_phase=uncorrected_phase)
    if savepath: fig.savefig(savepath,bbox_inches='tight')
    return fig,axs,stats
