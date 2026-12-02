"""CPU comparison runner. Default: a short smoke test, never a formal job.

Uses the original, unchanged core.batch_step. This is not a NUTS runner.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse, hashlib, json, multiprocessing as mp, platform, queue, sys, time, traceback
import numpy as np
import scipy
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from deblurring import core

def atomic_json(path, data):
    temporary=path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)

def signature(method,seeds,cfg):
    code_hash=hashlib.sha256((ROOT/'deblurring/core.py').read_bytes()+Path(__file__).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(dict(method=method,seeds=seeds,settings=cfg,code_sha256=code_hash),sort_keys=True).encode()).hexdigest()

def save_checkpoint(path,state):
    meta={k:state[k] for k in ['signature','completed','count','rng_batch','rng_noise']}
    arrays={k:state[k] for k in ['z','mean','M2','function_sum','blocks','cost_times','cost_stats']}
    temporary=path.with_suffix('.partial.npz')
    np.savez_compressed(temporary,**arrays,metadata=json.dumps(meta,allow_nan=False));temporary.replace(path)

def load_checkpoint(path):
    with np.load(path,allow_pickle=False) as f:
        result={k:f[k] for k in f.files if k!='metadata'}
        result.update(json.loads(str(f['metadata'])))
    return result

def run_group(m,method,seeds,cfg,out,resume=False,stop_after_retained=None):
    """Stop hook is used only for deterministic continuation validation."""
    shape=m['t'].shape;R=len(seeds);d=m['t'].size;n=m['e'].size
    h=cfg['h'];burn=cfg['burn_updates'];steps=cfg['retained_updates'];block=cfg['block_updates']
    P=cfg['batches'][method];nf=2*(len(m['probe_axes'])+len(m['mode_axes']))
    if block<1 or steps%block or cfg['checkpoint_updates']%block:raise ValueError('Block-aligned lengths required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/f'group_{seeds[0]}.checkpoint.npz';key=signature(method,seeds,cfg)
    state=dict(signature=key,completed=0,count=0,z=np.broadcast_to(m['initial_z'],(R,)+shape).copy(),
        mean=np.zeros((R,d)),M2=np.zeros((R,d)),function_sum=np.zeros((R,nf)),
        blocks=np.empty((0,R,nf)),cost_times=np.empty(0,dtype=np.int64),cost_stats=np.empty((0,R,2*d+nf)))
    br=[np.random.default_rng(s) for s in seeds];nr=[np.random.default_rng(s+10000000) for s in seeds]
    if resume and checkpoint.exists():
        state=load_checkpoint(checkpoint)
        if state['signature']!=key:raise ValueError('Checkpoint configuration, method or seeds changed')
        for j in range(R):
            br[j].bit_generator.state=state['rng_batch'][j];nr[j].bit_generator.state=state['rng_noise'][j]
    elif checkpoint.exists():raise FileExistsError('Use a fresh output directory or --resume')
    blocks=list(state['blocks']);cost_times=list(state['cost_times']);cost_stats=list(state['cost_stats'])
    buffer=np.empty((R,block)+shape);used=0
    stop=steps if stop_after_retained is None else stop_after_retained
    if stop%block or stop>steps:raise ValueError('Stop must be block aligned and <= retained_updates')
    for k in range(state['completed'],burn+stop):
        chi=np.stack([g.normal(size=shape) for g in nr])
        indices=np.stack([g.integers(n,size=cfg['component_gradients_per_update'])[:P] for g in br])
        z,sample=core.batch_step(m,state['z'],chi,indices,h,method)
        if not np.isfinite(z).all() or not np.isfinite(sample).all():
            raise FloatingPointError(f'Nonfinite {method}, seeds={seeds}, update={k}')
        state['z']=z;state['completed']=k+1
        if k<burn:continue
        buffer[:,used]=sample;used+=1;retained=k-burn+1
        if used!=block:continue
        values=core.stats(m,buffer)
        if not np.isfinite(values).all():raise FloatingPointError('Nonfinite statistic')
        dx=values[:,:,:d];block_mean=dx.mean(1);block_M2=((dx-block_mean[:,None])**2).sum(1)
        old=state['count'];new=old+used;delta=block_mean-state['mean']
        state['M2']+=block_M2+delta**2*(old*used/new)
        state['mean']+=delta*(used/new);state['count']=new
        fs=values[:,:,2*d:].sum(1);state['function_sum']+=fs;blocks.append(fs/used)
        del values,dx
        if retained in cfg['analysis_updates']:
            cost_times.append(retained)
            cost_stats.append(np.concatenate([state['mean'],state['M2']/new+state['mean']**2,state['function_sum']/new],axis=-1))
        used=0
        if retained%cfg['checkpoint_updates']==0 or retained==stop:
            state.update(rng_batch=[g.bit_generator.state for g in br],rng_noise=[g.bit_generator.state for g in nr],
                blocks=np.asarray(blocks),cost_times=np.asarray(cost_times,dtype=np.int64),cost_stats=np.asarray(cost_stats).reshape((-1,R,2*d+nf)))
            save_checkpoint(checkpoint,state)
    if state['count']!=stop:raise RuntimeError('Wrong retained sample count')
    state.update(rng_batch=[g.bit_generator.state for g in br],rng_noise=[g.bit_generator.state for g in nr],
        blocks=np.asarray(blocks),cost_times=np.asarray(cost_times,dtype=np.int64),cost_stats=np.asarray(cost_stats).reshape((-1,R,2*d+nf)))
    if stop==steps:
        final=out/f'group_{seeds[0]}.summary.npz';temporary=final.with_suffix('.partial.npz')
        np.savez_compressed(temporary,seeds=seeds,pixel_mean=m['map_x'].ravel()+state['mean'],
            pixel_variance=state['M2']/state['count'],observable_mean=state['function_sum']/state['count'],
            stats_mean=np.concatenate([state['mean'],state['M2']/state['count']+state['mean']**2,state['function_sum']/state['count']],axis=-1),
            function_blocks=state['blocks'],cost_updates=state['cost_times'],cost_stats=state['cost_stats'],
            final_internal_Y=state['z'],recorded_states=state['count'],completed_updates=state['completed'],
            component_gradients=state['completed']*cfg['component_gradients_per_update'],signature=key)
        temporary.replace(final)
    return state

def worker(method,seeds,cfg,out,resume,ready,start,done,cpu_id=None):
    try:
        if cpu_id is not None:
            if not hasattr(os, 'sched_setaffinity'):
                raise RuntimeError('CPU affinity was requested but is unavailable on this platform')
            os.sched_setaffinity(0, {cpu_id})
        m=core.load_model(ROOT/'outputs/prepared/model.npz')
        # Exercise exact worker shape before timing, then discard dummy state/RNG.
        R=len(seeds);dummy=np.broadcast_to(m['initial_z'],(R,)+m['t'].shape).copy()
        core.batch_step(m,dummy,np.zeros_like(dummy),np.zeros((R,cfg['batches'][method]),dtype=int),cfg['h'],method)
        core.stats(m,dummy[:,None])
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
        ready.put({'ready':True,'seed':seeds[0],'cpu_id':cpu_id,'affinity':affinity});start.wait()
        run_group(m,method,seeds,cfg,out,resume)
        done.put({'ok':True,'seed':seeds[0]})
    except BaseException:
        message={'ok':False,'seed':seeds[0],'error':traceback.format_exc()}
        ready.put(message);done.put(message)

def collect(q, processes, number):
    results=[]
    while len(results)<number:
        try:item=q.get(timeout=2)
        except queue.Empty:
            bad=[p.exitcode for p in processes if p.exitcode not in (None,0)]
            if bad:raise RuntimeError('Worker exited unexpectedly: '+str(bad))
            continue
        if item.get('ok') is False:raise RuntimeError(item['error'])
        results.append(item)
    return results

def resolve(protocol,mode):
    c=protocol['comparison'];s=protocol['statistics']
    seeds=c['seeds'];burn=c['burn_updates'];steps=c['retained_updates'];block=s['block_updates_at_main_h'];checkpoint=s['checkpoint_updates']
    if mode=='smoke':seeds=list(range(202629000,202629004));burn=10;steps=100;block=20;checkpoint=100
    cfg=dict(h=c['h'],burn_updates=burn,retained_updates=steps,block_updates=block,checkpoint_updates=checkpoint,
        batches=c['batches'],component_gradients_per_update=c['component_gradient_evaluations_per_update'],
        analysis_updates=sorted(set(round(t/c['h']) for t in s['analysis_physical_times'] if round(t/c['h'])<=steps)),
        model_sha256=protocol['target']['model_sha256'])
    return seeds,cfg

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'config.yaml'))
    p.add_argument('--mode',choices=['smoke','formal'],default='smoke')
    p.add_argument('--workers',type=int)
    p.add_argument('--cpu-list',help='Comma-separated logical CPU IDs; one distinct CPU per worker')
    p.add_argument('--method',choices=['all','CC-SGLD','CC-SGLM','SGLD','SGLM'],default='all')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/formal_sampling_new');p.add_argument('--resume',action='store_true')
    args=p.parse_args();protocol=yaml.safe_load(Path(args.config).read_text());seeds,cfg=resolve(protocol,args.mode)
    if hashlib.sha256((ROOT/'outputs/prepared/model.npz').read_bytes()).hexdigest()!=cfg['model_sha256']:raise ValueError('Frozen model changed')
    workers=args.workers or (2 if args.mode=='smoke' else protocol['execution']['cpu_worker_processes'])
    if workers<1 or len(seeds)%workers:raise ValueError('Workers must divide the replicate count equally')
    cpu_ids=None
    if args.cpu_list:
        cpu_ids=[int(value) for value in args.cpu_list.split(',')]
        if len(cpu_ids)!=workers:raise ValueError('--cpu-list must contain exactly one CPU per worker')
        if len(set(cpu_ids))!=len(cpu_ids):raise ValueError('--cpu-list entries must be distinct')
        if hasattr(os, 'sched_getaffinity'):
            unavailable=set(cpu_ids)-set(os.sched_getaffinity(0))
            if unavailable:raise ValueError('Requested CPUs are outside the available affinity mask: '+str(sorted(unavailable)))
    groups=[seeds[i:i+len(seeds)//workers] for i in range(0,len(seeds),len(seeds)//workers)]
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    methods=protocol['comparison']['execution_order'] if args.method=='all' else [args.method]
    atomic_json(out/'resolved_run.json',dict(mode=args.mode,settings=cfg,seeds=seeds,methods=methods,workers=workers,cpu_ids=cpu_ids,
        chains_per_worker=len(groups[0]),backend='numpy_scipy_cpu',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        hostname=platform.node(),core_sha256=hashlib.sha256((ROOT/'deblurring/core.py').read_bytes()).hexdigest()))
    ctx=mp.get_context('spawn')
    for method in methods:
        folder=out/method;folder.mkdir(exist_ok=True)
        if (folder/'timing.json').exists() and not args.resume:raise FileExistsError('Completed method output already exists')
        ready=ctx.Queue();done=ctx.Queue();start=ctx.Event()
        assignments=zip(groups,cpu_ids if cpu_ids is not None else [None]*workers)
        processes=[ctx.Process(target=worker,args=(method,g,cfg,str(folder),args.resume,ready,start,done,cpu_id)) for g,cpu_id in assignments]
        try:
            for process in processes:process.start()
            ready_reports=collect(ready,processes,workers)
            before=time.perf_counter();start.set();collect(done,processes,workers);seconds=time.perf_counter()-before
            for process in processes:process.join()
            valid=args.mode=='formal' and not args.resume
            atomic_json(folder/'timing.json',dict(method=method,elapsed_wall_seconds=seconds,running_time_min=seconds/60,
                primary_formal_time_valid=valid,mode=args.mode,resumed=args.resume,workers=workers,chains=len(seeds),
                cpu_ids=cpu_ids,worker_affinities=sorted(ready_reports,key=lambda item:item['seed']),
                scope='One complete method job; burn/RNG/updates/all-update statistics/checkpoints/final worker summaries included; setup/warmup/reference/analysis excluded',
                final_summary_files=[f'group_{g[0]}.summary.npz' for g in groups]))
            print(json.dumps(dict(method=method,running_time_min=seconds/60,formal_time_valid=valid)),flush=True)
        finally:
            for process in processes:
                if process.is_alive():process.terminate()
            for process in processes:process.join()
if __name__=='__main__':main()
