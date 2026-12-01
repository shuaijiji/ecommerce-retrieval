#!/usr/bin/env python3
"""Run both frozen 2B candidate arms with a shared 100-query engineering Pilot."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from candidate_coverage_common import ARMS, assert_protocol, validate
from rerank_pipeline import digest, load_rows, save
from run_reranker_8b_comparison import gpu_uuids, command


def run(out,plan,gpus):
    logs=out/'logs';logs.mkdir(exist_ok=True)
    attempts=out/'run_attempts.json'
    history=json.loads(attempts.read_text()) if attempts.exists() else []
    attempt=dict(started_unix=time.time(),physical_gpus=gpus,workers=plan['workers'],
                 reused_worker_results=any(next((out/arm).glob('worker_*/results/*.json'),None) is not None for arm in ARMS))
    history.append(attempt);save(history,attempts)
    started=time.perf_counter()
    def invoke(uuid,cmd,path):
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                                        OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        with path.open('a') as log:
            subprocess.run(cmd,env=env,cwd=plan['root'],stdout=log,stderr=subprocess.STDOUT,check=True)
    def checked_gate(destination,count):
        gate=json.loads((destination/'pilot_pass.json').read_text())
        config=json.loads((destination/'config.json').read_text())
        if gate['count']!=count or gate['config_sha256']!=digest(destination/'config.json'):
            raise ValueError('engineering Pilot receipt differs')
        assert_protocol(plan,config)
        return dict(count=count,config_sha256=digest(destination/'config.json'),
                    pilot_pass_sha256=digest(destination/'pilot_pass.json'))
    try:
        uuids=gpu_uuids(gpus)
        gates={}
        for arm in ARMS:
            destination=out/'pilot'/arm
            print(f'{arm} global engineering Pilot: 100 queries on GPU {gpus[0]}; {logs/(arm+"_pilot.log")}',flush=True)
            invoke(uuids[0],command(plan,out/'candidates'/(arm+'.jsonl'),destination,100),logs/(arm+'_pilot.log'))
            gates[arm]=checked_gate(destination,100)
        # Same selected IDs, not just the same count, in both global engineering Pilots.
        selected=[{r['photo_id'] for r in load_rows(out/'pilot'/arm/'predictions_100.jsonl')} for arm in ARMS]
        if selected[0]!=selected[1]:
            raise ValueError('engineering Pilot query sets differ')
        save(dict(arms=gates,plan_sha256=digest(out/'plan.json'),accuracy_used_for_gate=False),out/'engineering_gate.json')
        uuids=gpu_uuids(gpus)
        def worker(i):
            for arm in ARMS:
                shard=out/'shards'/arm/f'worker_{i}.jsonl';count=len(load_rows(shard))
                destination=out/arm/f'worker_{i}'
                for stage,n in [('pilot',100),('full',count)]:
                    print(f'{arm} worker {i} GPU {gpus[i]} {stage}: {n}',flush=True)
                    invoke(uuids[i],command(plan,shard,destination,n),logs/f'{arm}_worker_{i}_{stage}.log')
                    if stage=='pilot':
                        checked_gate(destination,100)
                assert_protocol(plan,json.loads((destination/'config.json').read_text()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            list(pool.map(worker,range(len(gpus))))
        validate(out)
        attempt['status']='inference_complete'
    except BaseException as error:
        attempt.update(status='failed',error=str(error));raise
    finally:
        attempt.update(wall_seconds=time.perf_counter()-started,finished_unix=time.time())
        save(history,attempts)
    from compare_candidate_coverage import report
    report(out,plan)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/code/ecommerce-retrieval'))
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--gpus',default='1,2,3,4,5,6,7')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args();gpus=a.gpus.split(',')
    if not 1<=len(gpus)<=8 or len(set(gpus))!=len(gpus) or not all(g.isdigit() for g in gpus):
        raise ValueError('choose 1-8 distinct physical GPU indices')
    if tuple(a.arms)!=ARMS or a.batch_size!=4:
        raise ValueError('both registered arms in control/union25 order and batch4 are required')
    root=a.root.resolve();out=(a.output_dir or root/'artifacts/train_v0/candidate_coverage_v1').resolve()
    with (out/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('Verifying frozen inputs and model...',flush=True)
        plan=validate(out)
        if plan['root']!=str(root) or plan['workers']!=len(gpus):
            raise ValueError('root/worker count differs from prepare; use a new output directory')
        if (out/'comparison.json').exists():
            raise ValueError('comparison already exists; use compare_candidate_coverage.py to recheck, not run again')
        run(out,plan,gpus)


if __name__=='__main__':
    main()
