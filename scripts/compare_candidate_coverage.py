#!/usr/bin/env python3
"""Report candidate coverage gains, fresh paired accuracy, cache drift and costs."""
import argparse
import fcntl
import json
from pathlib import Path
from candidate_coverage_common import ARMS, assert_protocol, candidate_ids, coverage, distribution, index, validate, verdict
from compare_embedding_recall import paired
from compare_retriever_rerank import compare_cases
from rerank_pipeline import digest, load_labels, load_rows, save, write_rows


def analysis(groups,candidates,predictions,cached,labels):
    ids=groups['all_2000'];metrics={}
    def flags(rows,qs,k):
        return [labels[q] in [r['item_id'] for r in rows[q]['ranking'][:k]] for q in qs]
    for name,qs in groups.items():
        arms={}
        for arm in ARMS:
            rows=[candidates[arm][q] for q in qs]
            c=coverage(rows,labels)
            c.update(top1=sum(flags(predictions[arm],qs,1))/len(qs),top3=sum(flags(predictions[arm],qs,3))/len(qs))
            c['accuracy_given_candidate_hit']=c['top1']/c['candidate_recall'] if c['candidate_recall'] else None
            arms[arm]=c
        metrics[name]=dict(arms=arms,paired={f'top{k}':paired(flags(predictions['control'],qs,k),flags(predictions['union25'],qs,k)) for k in (1,3)},
                           cached_vs_control={f'top{k}':paired(flags(cached,qs,k),flags(predictions['control'],qs,k)) for k in (1,3)})
    delta_scores=[];common_scores=[];cases=[];buckets={key:0 for key in ('rank1','rank2_or3','rank4_or_later','not_ranked')}
    for q in ids:
        cids=set(candidate_ids(candidates['control'][q]));uids=set(candidate_ids(candidates['union25'][q]))
        if not cids<=uids:
            raise ValueError('candidate subset violated during report')
        control=predictions['control'][q];union=predictions['union25'][q]
        for row in (union,cached[q]):
            for key in ('query_text','frame_paths','original_frames','encoded_frames'):
                if row[key]!=control[key]:
                    raise ValueError(f'query text/visual input differs: {q}/{key}')
        scores={r['item_id']:r['score'] for r in control['ranking']}
        old={r['item_id']:r['score'] for r in cached[q]['ranking']}
        if set(scores)!=set(old):
            raise ValueError('cached control membership differs')
        delta_scores.extend(abs(scores[i]-old[i]) for i in scores)
        new_scores={r['item_id']:r['score'] for r in union['ranking']}
        common_scores.extend(abs(scores[i]-new_scores[i]) for i in scores)
        truth=labels[q];rank=next((i for i,r in enumerate(union['ranking'],1) if r['item_id']==truth),None)
        newly_covered=truth not in cids and truth in uids
        if newly_covered:
            key='not_ranked' if rank is None else 'rank1' if rank==1 else 'rank2_or3' if rank<=3 else 'rank4_or_later'
            buckets[key]+=1
        first=union['ranking'][0]['item_id']
        harmed=control['ranking'][0]['item_id']==truth and first!=truth
        cases.append(dict(photo_id=q,truth=truth,newly_covered=newly_covered,truth_rank_union25=rank,
                          control_count=len(cids),union25_count=len(uids),added_count=len(uids-cids),
                          harmed= harmed, harmed_winner_is_added= harmed and first not in cids,
                          control_top3=[r['item_id'] for r in control['ranking'][:3]],
                          union25_top3=[r['item_id'] for r in union['ranking'][:3]]))
    engineering={arm:dict(seconds=distribution([predictions[arm][q]['seconds'] for q in ids]),
                           peak_memory_gib=max(predictions[arm][q]['peak_memory_gib'] for q in ids)) for arm in ARMS}
    ratio=engineering['union25']['seconds']['mean']/engineering['control']['seconds']['mean']
    decision=verdict(metrics['all_2000']['paired']['top1'],ratio)
    drift=dict(cached_vs_fresh_control_score_absolute_difference=distribution(delta_scores),
               fresh_control_vs_union25_shared_item_score_absolute_difference=distribution(common_scores),
               note='Input candidate order is sorted in both fresh arms; cache used its original order. Paired accuracy drift reported separately; shared-score drift also captures batch composition effects.')
    attribution=dict(newly_covered_count=sum(buckets.values()),newly_covered_truth_ranks=buckets,
                      harmed_count=sum(r['harmed'] for r in cases),
                      harmed_by_added_winner=sum(r['harmed_winner_is_added'] for r in cases),
                      harmed_by_shared_winner=sum(r['harmed'] and not r['harmed_winner_is_added'] for r in cases))
    return dict(metrics=metrics,engineering=engineering,mean_latency_ratio=ratio,decision=decision),drift,attribution,cases


def report(out,plan):
    _,labels=load_labels(Path(plan['root'])/'artifacts/train_v0/clean_labels.jsonl')
    candidates={arm:index(load_rows(out/'candidates'/(arm+'.jsonl'))) for arm in ARMS}
    predictions={}
    for arm in ARMS:
        merged=[]
        for i in range(plan['workers']):
            count=len(load_rows(out/'shards'/arm/f'worker_{i}.jsonl'))
            merged+=load_rows(out/arm/f'worker_{i}'/f'predictions_{count}.jsonl')
        predictions[arm]=index(merged)
        write_rows(sorted(merged,key=lambda r:r['photo_id']),out/arm/'predictions_2000.jsonl')
    cases=[(arm,out/'candidates'/(arm+'.jsonl'),out/arm/'predictions_2000.jsonl',
            sorted((out/arm).glob('worker_*/config.json'))) for arm in ARMS]
    checked=compare_cases(cases,labels,expected=plan['count']);assert_protocol(plan,checked['reranker_protocol'])
    cached=index(load_rows(Path(plan['source'])/'raw/predictions_2000.jsonl'))
    groups={**json.loads((out/'split.json').read_text()),'all_2000':sorted(candidates['control'])}
    result,drift,attribution,rows=analysis(groups,candidates,predictions,cached,labels)
    attempts=json.loads((out/'run_attempts.json').read_text()) if (out/'run_attempts.json').exists() else []
    result.update(objective=plan['objective'],plan_sha256=digest(out/'plan.json'),gates=plan['gates'],
                  prediction_sha256={arm:digest(out/arm/'predictions_2000.jsonl') for arm in ARMS},
                  run_attempts=attempts, inference_attempt_wall_seconds=sum(r['wall_seconds'] for r in attempts),
                  wall_time_scope='launcher Pilot + worker Pilot/full + model loads + hash validation; excludes prepare/report; resumed attempts include reused outputs',
                  development_set_reused=True,independent_confirmation_required=True,official_test_used=False,
                  automatic_promotion=False,interpretation='Fresh same-run control vs union25 is primary; cached control diagnoses drift. P values are descriptive on reused development data. No automatic independent evaluation or official submission.')
    write_rows(rows,out/'paired_cases.jsonl');save(drift,out/'drift.json');save(attribution,out/'attribution.json')
    save(result,out/'comparison.json');print(json.dumps(result,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/code/ecommerce-retrieval'))
    p.add_argument('--output-dir',type=Path)
    a=p.parse_args();out=(a.output_dir or a.root/'artifacts/train_v0/candidate_coverage_v1').resolve()
    with (out/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report(out,validate(out))


if __name__=='__main__':
    main()
