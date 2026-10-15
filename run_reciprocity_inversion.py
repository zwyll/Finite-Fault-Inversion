"""Run one independent finite-fault annealing chain with reciprocal kernels."""
from pathlib import Path
import argparse,json,os,time,hashlib
import numpy as np
import sa_inversion_heatbath_GPU_MPI_v2 as annealer
from reciprocal_adapter import configure_annealer,load_case


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--chain-id',type=int,default=0)
    parser.add_argument('--cpu',action='store_true',help='Explicit CPU execution; default requires a working GPU')
    args=parser.parse_args();config,root,matrix,obs=load_case(args.config)
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    forward=configure_annealer(annealer,config,root,args.chain_id)
    annealer.USE_GPU_FORWARD=not args.cpu;annealer.REQUIRE_GPU=not args.cpu
    annealer.USE_GPU_MYW_ACCEL=not args.cpu
    gpu=None
    if not args.cpu:
        import cupy as cp
        cp.cuda.Device(0).use();cp.arange(2).sum().item()
        gpu={'cupy_version':cp.__version__,'name':cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}
    objective_settings={'misfit':config.get('misfit','time'),'normalization':'station_max_component_rms' if annealer.NORMALIZE_TRACES else 'none',
       'residual_unit':'dimensionless' if annealer.NORMALIZE_TRACES else config.get('unnormalized_velocity_unit','m/s'),
       'l1_weight_for_si_arrays':annealer.WAVELET_L1_WEIGHT,'squared_l2_weight_for_si_arrays':annealer.WAVELET_L2_WEIGHT,
       'correlation_weight':annealer.WAVELET_HIGH_GROUP_WEIGHT,'saved_waveform_unit':'m/s'}
    if annealer._reciprocal_wavelet is not None:
        objective_settings['wavelet']=annealer._reciprocal_wavelet.metadata
        if not any(b['group']=='correlation' for b in annealer._reciprocal_wavelet.bands):
            objective_settings['correlation_weight']=0.
    manifest={'config':config,'objective_settings':objective_settings,'chain_id':args.chain_id,'seed':annealer.RNG_SEED,'gpu':gpu,
              'started_epoch':time.time(),'job_id':os.environ.get('SLURM_JOB_ID'),
              'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    (args.output/'started.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'chain':args.chain_id,'gpu':gpu,'fit_samples':annealer.N_POINTS_USED,'parameters':5*config['n_patches'],'filtering':'post-convolution','replica_exchange':False,'objective_settings':objective_settings}),flush=True)
    distances=np.load(root/config['distances']);geometry=np.load(root/config['geometry'])
    os.chdir(args.output)
    result=annealer.run_sa(matrix,obs.ravel(),distances,fault_geom=geometry,
                          strike=float(config['strike_deg']),dip=float(config['dip_deg']))
    np.save('best_parameters.npy',result.x_best)
    np.save('history.npy',np.asarray(result.history))
    # Recompute the saved best model on CPU; never save the final current state as best.
    gss,gds=annealer.precompute_g_ffts(matrix)
    contrib=annealer.compute_per_subfault_contribs(result.x_best,matrix,gss,gds,distances)
    predicted=np.sum(contrib,axis=0).reshape(obs.shape);np.save('best_velocity_ENU.npy',predicted)
    nfit=annealer.N_POINTS_USED
    norms=np.ones(obs.shape[0])
    if annealer.NORMALIZE_TRACES:
        component_rms=np.sqrt(np.mean(obs[:,:nfit]**2,axis=1))
        component_rms=np.where(component_rms>1e-10,component_rms,1.)
        norms=component_rms.reshape(config['n_stations'],3).max(axis=1).repeat(3)
    # This verification must use NumPy even when the annealer used a GPU.
    annealer.USE_GPU_MYW_ACCEL=False
    wave=annealer.compute_waveform_misfit(obs.ravel(),predicted.ravel(),norms)
    reg=annealer.compute_regularization_terms(result.x_best);actual=wave+reg['total']
    if not np.isfinite(predicted).all() or not np.isclose(actual,result.f_best,rtol=2e-5,atol=2e-6):
        raise RuntimeError(f'Saved best-model objective mismatch: recomputed {actual}, stored {result.f_best}')
    (args.output/'completed.json').write_text(json.dumps({'best_objective':actual,'waveform_objective':wave,'regularization':reg,'objective_settings':objective_settings,
       'stored_best_objective':result.f_best,'moment_nm':float(np.dot(np.load(root/config['mu_area']),result.x_best[:4*config['n_patches']:4])),
       'elapsed_s':time.time()-manifest['started_epoch'],'chain_id':args.chain_id,'sweeps':len(result.history)-1},indent=2)+'\n')
    print('Completed and verified saved best model.',flush=True)
if __name__=='__main__':main()
