"""CPU-only candidate coverage protocol, construction and provenance checks."""
import json
import math
from pathlib import Path
from rerank_pipeline import digest, load_rows

ARMS = ('control', 'union25')
GATES = dict(min_top1_delta=0.02, max_p_exclusive=0.05, max_mean_latency_ratio=2.0)


def index(rows):
    result = {r['photo_id']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate query IDs')
    return result


def candidate_ids(row):
    ids = [c['item_id'] for c in row['candidates']]
    if not ids or any(not isinstance(i, str) or not i.isdigit() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('empty, duplicate or invalid candidate IDs')
    return ids


def build_candidates(control_rows, expanded_rows, routes):
    """No label argument: membership/order depend only on saved candidates and retrieval."""
    control, expanded = index(control_rows), index(expanded_rows)
    if set(control) != set(expanded) or set(control) != set(routes):
        raise ValueError('query coverage differs')
    result = {arm: [] for arm in ARMS}
    details = []
    for q in sorted(control):
        current = set(candidate_ids(control[q]))
        full = set(candidate_ids(expanded[q]))
        selected = set()
        for mode in ('vision', 'multimodal'):
            row = routes[q][mode]
            ids, scores = row['top_item_ids'], row['top_scores']
            if (row['photo_id'] != q or len(ids) != len(scores) or not ids or len(ids) > 100 or
                    len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i.isdigit() for i in ids) or
                    any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in scores) or
                    any(a < b for a, b in zip(scores, scores[1:]))):
                raise ValueError(f'invalid retrieval: {q}/{mode}')
            selected.update(ids[:25])
        if full != selected:
            raise ValueError(f'cached full Top25 differs from retrieved union: {q}')
        if not current <= selected:
            raise ValueError(f'control not subset of union25: {q}, outside={sorted(current-selected)}')
        # Same stable label-free ordering policy in both arms; reranker reads item metadata itself.
        for arm, ids in [('control', current), ('union25', selected)]:
            result[arm].append(dict(photo_id=q, candidates=[dict(item_id=i) for i in sorted(ids)]))
        details.append(dict(photo_id=q, control_count=len(current), union25_count=len(selected),
                            added_count=len(selected-current),
                            route_top25_overlap=sum(len(routes[q][m]['top_item_ids'][:25]) for m in ('vision','multimodal'))-len(selected)))
    return result, details


def distribution(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError('empty or nonfinite distribution')
    ordered = sorted(values)
    def quantile(p):
        point = (len(ordered)-1)*p
        lo = int(point); hi = min(lo+1, len(ordered)-1)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(point-lo)
    return dict(count=len(values), mean=sum(values)/len(values), p50=quantile(.5),
                p95=quantile(.95), p99=quantile(.99), maximum=ordered[-1])


def coverage(rows, labels):
    return dict(count=len(rows), candidate_recall=sum(labels[r['photo_id']] in candidate_ids(r) for r in rows)/len(rows),
                candidates=distribution([len(candidate_ids(r)) for r in rows]))


def validate(out):
    plan=json.loads((out/'plan.json').read_text())
    if plan['output'] != str(out) or plan['gates'] != GATES:
        raise ValueError('plan output or preregistered gates changed')
    for path, expected in {**plan['inputs'], **plan['generated']}.items():
        if digest(path) != expected:
            raise ValueError(f'frozen input changed: {path}')
    for path, target in plan['data_links'].items():
        if not Path(path).is_symlink() or Path(path).resolve() != Path(target).resolve():
            raise ValueError('source media/metadata link changed')
    model = Path(plan['model'])
    if {p.name:digest(p) for p in model.iterdir() if p.is_file()} != plan['model_files']:
        raise ValueError('model/tokenizer files changed')
    return plan


def assert_protocol(plan, config):
    protocol={k:v for k,v in config.items() if k!='candidate_sha256'}
    if protocol != plan['baseline_protocol']:
        raise ValueError('scoring model, preprocessing or runtime differs from frozen 2B protocol')


def verdict(metric, ratio):
    delta=metric['trained']-metric['baseline']
    benefit=(delta >= GATES['min_top1_delta']-1e-12 and metric['paired_p_two_sided'] < GATES['max_p_exclusive'])
    cost=ratio <= GATES['max_mean_latency_ratio']
    return dict(benefit_gate=benefit, cost_gate=cost, independent_confirmation_candidate=benefit and cost,
                decision='freeze for independent confirmation' if benefit and cost else
                         'budget review required before confirmation' if benefit else 'retain current system',
                automatic_promotion=False)
