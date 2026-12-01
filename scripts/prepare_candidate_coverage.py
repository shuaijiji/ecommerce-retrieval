#!/usr/bin/env python3
"""Prepare fixed 2B dynamic-candidate vs per-route Top25 union experiment; CPU only."""
import argparse
import json
from pathlib import Path
from candidate_coverage_common import ARMS, GATES, build_candidates, coverage, index
from rerank_pipeline import digest, load_labels, load_rows, save, write_rows
from run_reranker_text_ablation import validate_plan
from run_reranker_8b_comparison import checked_baseline


def prepare(root, out, workers):
    if out.exists():
        raise ValueError('prepare requires a new output directory; preserve existing evidence')
    source=root/'artifacts/train_v0/reranker_text_ablation_v1'
    print('Verifying frozen 2B baseline and source hashes...', flush=True)
    previous=validate_plan(source)
    report=json.loads((source/'comparison.json').read_text())
    if report['plan_sha256'] != digest(source/'plan.json'):
        raise ValueError('completed source comparison differs from its plan')
    labels_path=root/'artifacts/train_v0/clean_labels.jsonl'
    _, labels=load_labels(labels_path)
    baseline=checked_baseline(source, labels)
    for k in (1,3):
        if abs(baseline['arms']['raw'][f'system_top{k}']-report['metrics']['all_2000'][f'top{k}']['baseline'])>1e-12:
            raise ValueError('source baseline no longer reproduces completed result')
    expanded=root/'artifacts/train_v0/retriever_dynamic_top25_7gpu_v1/candidates/pilot100.jsonl'
    if previous['inputs'].get(str(expanded)) != digest(expanded):
        raise ValueError('full Top25 source not frozen by completed baseline')
    control=load_rows(source/'candidates/raw.jsonl')
    frozen_cases=index(load_rows(source/'cached_baseline_cases.jsonl'))
    routes={}; retrieval_files=[]
    for n,row in enumerate(control,1):
        q=row['photo_id']; routes[q]={}
        for mode in ('vision','multimodal'):
            path=root/'artifacts/train_v0/embedding_pilot_eval_v1/retrieval/results'/mode/(q+'.json')
            if digest(path)!=frozen_cases[q]['retrieval_hashes'][mode]:
                raise ValueError(f'retrieval differs from frozen source: {path}')
            routes[q][mode]=json.loads(path.read_text()); retrieval_files.append(path)
        if n%500==0:
            print(f'Loaded retrieval {n}/{len(control)}',flush=True)
    candidates, details=build_candidates(control, load_rows(expanded), routes)
    if len(control)!=2000:
        raise ValueError('expected fixed 2000 development queries')
    split=json.loads((source/'split.json').read_text())
    ids={r['photo_id'] for r in control}
    if (set(split)!= {'calibration','test'} or any(len(v)!=1000 for v in split.values()) or
            len(set(split['calibration']+split['test']))!=2000 or set(split['calibration']+split['test'])!=ids):
        raise ValueError('source development split invalid')
    # Labels are used only after label-free construction, for descriptive coverage reporting.
    groups={**split,'all_2000':sorted(ids)}
    cover={name:{arm:coverage([r for r in candidates[arm] if r['photo_id'] in set(qs)],labels)
                 for arm in ARMS} for name,qs in groups.items()}
    out.mkdir(parents=True)
    for arm in ARMS:
        write_rows(candidates[arm],out/'candidates'/(arm+'.jsonl'))
        for worker in range(workers):
            write_rows(candidates[arm][worker::workers],out/'shards'/arm/f'worker_{worker}.jsonl')
    write_rows(details,out/'candidate_differences.jsonl')
    save(split,out/'split.json'); save(cover,out/'coverage_report.json')
    inputs={**previous['inputs'], **previous['generated']}
    for path in [source/'plan.json',source/'comparison.json',source/'raw/predictions_2000.jsonl',
                 *sorted((source/'raw').glob('worker_*/config.json')), *retrieval_files]:
        inputs[str(path)]=digest(path)
    for name in ('candidate_coverage_common.py','prepare_candidate_coverage.py','run_candidate_coverage.py',
                 'compare_candidate_coverage.py','run_reranker_8b_comparison.py'):
        path=root/'scripts'/name;inputs[str(path)]=digest(path)
    generated={str(p):digest(p) for p in out.rglob('*') if p.is_file()}
    model=Path(previous['model'])
    plan=dict(root=str(root), output=str(out), source=str(source), workers=workers, count=2000,
              model=str(model), model_files={p.name:digest(p) for p in model.iterdir() if p.is_file()},
              data_root=str(source/'data/raw'), data_links=previous['data_links'],
              baseline_protocol=baseline['reranker_protocol'], inputs=inputs, generated=generated,
              gates=GATES, primary='all_2000 Top1; Top3 secondary',
              candidate_order='lexicographic item_id in both arms; label-free',
              objective='frozen trained2B dynamic candidates vs full per-route Top25 union',
              development_set_reused=True, official_test_used=False, automatic_promotion=False)
    save(plan,out/'plan.json')
    print(json.dumps(cover['all_2000'],ensure_ascii=False,indent=2))
    print(f'Prepared 2000 queries, {workers} workers; no GPU inference. Output: {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/code/ecommerce-retrieval'))
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--gpus',default='1,2,3,4,5,6,7')
    a=p.parse_args();gpus=a.gpus.split(',')
    if not 1<=len(gpus)<=8 or len(set(gpus))!=len(gpus) or not all(g.isdigit() for g in gpus):
        raise ValueError('choose 1-8 distinct physical GPU indices')
    root=a.root.resolve(); out=(a.output_dir or root/'artifacts/train_v0/candidate_coverage_v1').resolve()
    prepare(root,out,len(gpus))


if __name__=='__main__':
    main()
