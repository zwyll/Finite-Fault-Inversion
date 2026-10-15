"""Forward adapter for dt-weighted, finite-ramp reciprocal velocity kernels.

The legacy annealer's proposal/cache logic is retained. This module supplies
its CPU/GPU forward hooks, case dimensions, initialization and regularization.
Each chain is independent; this adapter does not enable replica exchange.
"""
from pathlib import Path
import json,math
import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import butter,sosfiltfilt


def cumulative_asymmetric_cosine(time,t1,t2,xp=np):
    """Unit cumulative slip; its derivative is the two-lobe cosine slip rate."""
    total=t1+t2
    rise=(time-t1/xp.pi*xp.sin(xp.pi*time/t1))/total
    fall=(time+t2/xp.pi*xp.sin(xp.pi*(time-t1)/t2))/total
    return xp.where(time<=0,0.,xp.where(time<t1,rise,xp.where(time<total,fall,1.)))


def interval_rates(params,dt,npoints,xp=np):
    """Return mean slip rate on [k*dt,(k+1)*dt], including fractional onset."""
    slip,rake,t1,t2,onset=map(float,params)
    if not (t1>0 and t2>0 and dt>0 and slip>=0 and onset>=0):
        raise ValueError('Invalid slip, rise durations, timestep or rupture onset')
    edges=xp.arange(npoints+1,dtype=xp.float64)*dt-onset
    c=cumulative_asymmetric_cosine(edges,t1,t2,xp)
    return slip*xp.diff(c)/dt


class ReciprocalForward:
    def __init__(self,config):
        self.config=config;self.dt=float(config['dt_s']);self.nt=int(config['n_points'])
        self.ntr=int(config['n_stations'])*int(config['n_components'])
        self.npad=next_fast_len(2*self.nt-1)
        self.lowpass=butter(int(config['lowpass_order']),float(config['lowpass_hz']),fs=1/self.dt,output='sos')
        hp=config.get('synthetic_highpass_hz')
        self.highpass=None if hp is None else butter(int(config['synthetic_highpass_order']),hp,btype='highpass',fs=1/self.dt,output='sos')
        self.gpu_sos=None

    def filter_prediction(self,values,xp=np):
        """Linear filtering AFTER convolution, never prefilter finite kernels."""
        if xp is np:
            if self.highpass is not None:values=sosfiltfilt(self.highpass,values,axis=-1)
            return sosfiltfilt(self.lowpass,values,axis=-1)
        from cupyx.scipy.signal import sosfiltfilt as gpu_filter
        if self.gpu_sos is None:
            self.gpu_sos=(None if self.highpass is None else xp.asarray(self.highpass),xp.asarray(self.lowpass))
        hp,lp=self.gpu_sos
        if hp is not None:values=gpu_filter(hp,values,axis=-1)
        return gpu_filter(lp,values,axis=-1)

    def from_fft(self,params,gss,gds,xp=np):
        rate=interval_rates(params,self.dt,self.nt,xp)
        rf=xp.fft.rfft(rate,n=self.npad)
        rake=math.radians(float(params[1]))
        spectrum=(gss*math.cos(rake)+gds*math.sin(rake))*rf[None,:]
        values=xp.fft.irfft(spectrum,n=self.npad,axis=-1)[:,:self.nt]
        return self.filter_prediction(values,xp).reshape(-1)

    def from_time(self,patch,params,gss,gds):
        return self.from_fft(params,np.fft.rfft(gss,n=self.npad,axis=-1),np.fft.rfft(gds,n=self.npad,axis=-1))

    def full_rates(self,matrix,coefficients,xp=np):
        """Arbitrary SS/DS interval rates, for an independent direct-run check."""
        if coefficients.shape!=(self.nt,matrix.shape[1]):raise ValueError('Rate matrix shape mismatch')
        rf=xp.fft.rfft(xp.asarray(coefficients),n=self.npad,axis=0)
        values=[]
        for i in range(self.ntr):
            block=xp.asarray(matrix[i*self.nt:(i+1)*self.nt])
            gf=xp.fft.rfft(block,n=self.npad,axis=0)
            values.append(xp.fft.irfft(xp.sum(gf*rf,axis=1),n=self.npad)[:self.nt])
        return self.filter_prediction(xp.stack(values),xp)


def configure_annealer(module,config,root,chain_id=0):
    """Configure the established annealer explicitly, preserving legacy defaults."""
    root=Path(root);n=int(config['n_patches']);nt=int(config['n_points']);dt=float(config['dt_s'])
    if not config.get('dt_in_kernel') or not np.isclose(config['source_ramp_s'],dt):
        raise ValueError('This adapter requires dt-weighted kernels whose ramp spans one output interval')
    forward=ReciprocalForward(config)
    module.N_SUBFAULTS=n;module.N_STATIONS=int(config['n_stations']);module.N_COMPONENTS=int(config['n_components'])
    module.N_POINTS=nt;module.DT=dt;module.N_PAD=forward.npad
    module.N_POINTS_USED=min(nt,int(math.floor(config['fit_end_s']/dt+1e-8))+1)
    module.GRID_NX=int(config['grid_nx']);module.GRID_NY=int(config['grid_ny'])
    if module.GRID_NX*module.GRID_NY!=n:raise ValueError('Fault grid size mismatch')
    module.FS=1/dt;module.NYQUIST=.5/dt
    # Filtering is supplied by the forward hooks. Observations are already processed.
    normalize=config.get('normalize_traces',True)
    if not isinstance(normalize,bool):raise ValueError('normalize_traces must be a JSON boolean')
    unit=config.get('unnormalized_velocity_unit','m/s')
    if unit not in ('m/s','cm/s'):raise ValueError('unnormalized_velocity_unit must be m/s or cm/s')
    if normalize and unit!='m/s':raise ValueError('unnormalized_velocity_unit applies only with normalize_traces=false')
    module.USE_FILTER=False;module.NORMALIZE_TRACES=normalize
    module.PRECOMPUTE_G_FFT=True;module.FFT_COMPLEX64=True
    module.USE_WAVELET_MISFIT=False;module.USE_SPECTRAL_GROUP_MISFIT=False
    module.USE_L1L2_CORR_TIME_MISFIT=True;module.USE_ENVELOPE_CORRELATION_TIME=False
    # Arrays and saved waveforms remain SI. Convert the residual's physical
    # unit through the L1/L2 coefficients, identically on CPU and GPU. This is
    # one fixed conversion for every trace, not data-dependent normalization.
    unit_mps=1. if normalize or unit=='m/s' else .01
    module.WAVELET_L1_WEIGHT=.5/unit_mps;module.WAVELET_L2_WEIGHT=.5/(unit_mps*unit_mps)
    module.WAVELET_LOW_GROUP_WEIGHT=1.;module.WAVELET_HIGH_GROUP_WEIGHT=.1
    from reciprocal_wavelet import configure_wavelet
    configure_wavelet(module,config)
    module.USE_REPLICA_EXCHANGE=False
    for key,target in [('slip_m','SLIP_BOUNDS'),('rake_deg','RAKE_BOUNDS'),('t1_s','T1_BOUNDS'),('t2_s','T2_BOUNDS')]:
        setattr(module,target,tuple(config['bounds'][key]))
    module.V_RUP_MIN,module.V_RUP_MAX=config['bounds']['rupture_velocity_kmps']
    a=config['annealing'];module.MAX_OUTER=int(a['outer']);module.INNER_PER_TEMP=int(a['inner'])
    module.COOLING=float(a['cooling']);module.WARMUP_MOVES=int(a['warmup']);module.CALIBRATE_T0=True
    module.RNG_SEED=int(a['seed'])+chain_id;module.T_MIN=1e-12
    module.CHECKPOINT_EVERY_SWEEPS=int(a['checkpoint_every']);module.CHECKPOINT_BASENAME='model'
    module.STF_FREQ_CACHE_MAX=64;module.ACCEPTANCE_MODE='heatbath'
    module.subfault_forward_contrib=forward.from_time
    module.subfault_forward_contrib_from_fft=lambda params,gss,gds:forward.from_fft(params,gss,gds)
    module.subfault_forward_contrib_from_fft_gpu=lambda params,gss,gds,cp:forward.from_fft(params,gss,gds,cp)
    muarea=np.load(root/config['mu_area']);initial=np.load(root/config['initial_model'])
    if muarea.shape!=(n,) or initial.shape!=(5*n,) or not np.all(muarea>0):raise ValueError('Invalid source normalization/initial model')
    r=config['regularization']
    def initialize(rng,bounds):
        x=initial.copy();slips=x[:4*n:4];rakes=x[1:4*n:4]
        if chain_id==1:
            slips*=rng.uniform(.7,1.3,n);rakes+=rng.normal(0,10,n)
            x[2:4*n:4]*=rng.uniform(.8,1.2,n);x[3:4*n:4]*=rng.uniform(.8,1.2,n)
            x[4*n:]*=rng.uniform(.8,1.2,n)
        elif chain_id>=2:
            slips[:]=float(r['moment_target_nm'])/float(muarea.sum())*rng.uniform(.6,1.4,n)
            rakes[:]=rng.normal(-90,15,n);x[2:4*n:4]=rng.uniform(.8,2.5,n);x[3:4*n:4]=rng.uniform(.8,2.5,n)
            x[4*n:]=rng.uniform(1500,3000,n)
        x[1:4*n:4]=(rakes+180)%360-180
        return np.clip(x,[b[0] for b in bounds],[b[1] for b in bounds])
    module.compute_initial_model=initialize
    module.REGULARIZE=True
    def regularize(x):
        slips=x[:4*n:4]/float(r['slip_scale_m']);vel=x[4*n:]/float(r['rupture_velocity_scale_mps'])
        shape=(module.GRID_NY,module.GRID_NX)
        grid=slips.reshape(shape);pad=np.pad(grid,1)
        # Fixed scales shared by independent chains, not each random initial state.
        sp=float(np.mean(np.concatenate([np.diff(pad,axis=0).ravel(),np.diff(pad,axis=1).ravel()])**2))
        v=vel.reshape(shape);rp=float(np.mean(np.concatenate([np.diff(v,axis=0).ravel(),np.diff(v,axis=1).ravel()])**2))
        moment=float(np.dot(muarea,x[:4*n:4]));mp=(moment/float(r['moment_target_nm'])-1)**2
        terms={'slip':r['slip_weight']*sp,'rup':r['rupture_weight']*rp,'moment':r['moment_weight']*mp}
        terms['total']=sum(terms.values());return terms
    module.compute_regularization_terms=regularize
    module._compute_moment_from_slip=lambda slips:(float(np.dot(muarea,slips)),None)
    return forward


def load_case(path):
    path=Path(path).resolve();config=json.loads(path.read_text());root=path.parent
    meta=json.loads((root/config['kernel_metadata']).read_text())
    if meta['station_order']!=config['station_order'] or meta['trace_order_export']!=config['component_order']:
        raise ValueError('Station/component ordering does not match the kernel manifest')
    if not np.isclose(meta['output_dt_s'],config['dt_s']):raise ValueError('Sampling mismatch')
    matrix=np.load(root/config['kernel_matrix'],mmap_mode='r')
    obs=np.load(root/config['observations']);valid=np.load(root/config['valid_mask'])
    ntr=config['n_stations']*config['n_components'];nt=config['n_points']
    if matrix.shape!=(ntr*nt,2*config['n_patches']) or obs.shape!=(ntr,nt):raise ValueError('Kernel/data dimensions mismatch')
    nfit=int(round(config['fit_end_s']/config['dt_s']))+1
    if valid.shape!=obs.shape or not valid[:,:nfit].all() or not np.isfinite(obs).all():raise ValueError('Missing/nonfinite observed samples in fitting window')
    return config,root,matrix,obs
