import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from candidate_coverage_common import ARMS,GATES,build_candidates,assert_protocol,coverage,validate,verdict
from compare_candidate_coverage import analysis,report
from rerank_pipeline import digest,save,write_rows
from run_reranker_8b_comparison import command


def candidate(q,ids):
    return dict(photo_id=q,candidates=[dict(item_id=i) for i in ids])


def prediction(q,ids):
    return dict(photo_id=q,ranking=[dict(item_id=i,score=1-n*.1) for n,i in enumerate(ids)],seconds=2,
                peak_memory_gib=5,query_text='same text',frame_paths=['same.jpg'],original_frames=1,encoded_frames=2)


class CandidateCoverageTest(unittest.TestCase):
    def fixture(self):
        control=[candidate('1',['2','1']),candidate('2',['4'])]
        full=[candidate('1',['3','2','1']),candidate('2',['4','5'])]
        routes={q:{m:dict(photo_id=q,top_item_ids=ids,top_scores=[1-n*.1 for n in range(len(ids))])
                   for m in ('vision','multimodal')} for q,ids in [('1',['1','2','3']),('2',['4','5'])]}
        return control,full,routes

    def test_label_free_construction_order_and_coverage(self):
        control,full,routes=self.fixture()
        rows,details=build_candidates(control,full,routes)
        self.assertEqual(rows['control'][0],candidate('1',['1','2']))
        self.assertEqual(rows['union25'][0],candidate('1',['1','2','3']))
        labels={'1':'3','2':'4'}
        self.assertEqual(coverage(rows['control'],labels)['candidate_recall'],.5)
        self.assertEqual(coverage(rows['union25'],labels)['candidate_recall'],1)
        self.assertEqual(details[0]['added_count'],1)
        # Different labels cannot affect construction; the builder has no label input.
        self.assertEqual(build_candidates(control,full,routes)[0],rows)

    def test_outside_top25_is_not_added(self):
        ids=[str(i) for i in range(1,101)]
        route=dict(photo_id='1',top_item_ids=ids,top_scores=[1-i*.001 for i in range(100)])
        rows,_=build_candidates([candidate('1',['1'])],[candidate('1',ids[:25])],
                                {'1':{m:route for m in ('vision','multimodal')}})
        self.assertEqual(len(rows['union25'][0]['candidates']),25)
        self.assertNotIn('26',[c['item_id'] for c in rows['union25'][0]['candidates']])

    def test_invalid_candidates_routes_and_subset_fail(self):
        for kind in ('duplicate','query','subset','route','full'):
            c,f,r=self.fixture()
            if kind=='duplicate': c[0]['candidates'].append(dict(item_id='2'))
            if kind=='query': f.pop()
            if kind=='subset': c[0]['candidates'].append(dict(item_id='99'))
            if kind=='route': r['1']['vision']['top_scores'][0]=float('nan')
            if kind=='full': f[0]['candidates'].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):build_candidates(c,f,r)

    def test_protocol_and_fixed_gates(self):
        plan={'baseline_protocol':{'batch_size':4,'torch':'frozen','model':'2b'}}
        assert_protocol(plan,{**plan['baseline_protocol'],'candidate_sha256':'different by arm'})
        with self.assertRaises(ValueError):assert_protocol(plan,{**plan['baseline_protocol'],'torch':'changed'})
        self.assertTrue(verdict(dict(baseline=.5,trained=.52,paired_p_two_sided=.01),2)['independent_confirmation_candidate'])
        self.assertFalse(verdict(dict(baseline=.5,trained=.519,paired_p_two_sided=.001),1)['benefit_gate'])
        self.assertFalse(verdict(dict(baseline=.5,trained=.53,paired_p_two_sided=.05),1)['benefit_gate'])
        self.assertFalse(verdict(dict(baseline=.5,trained=.53,paired_p_two_sided=.001),2.01)['cost_gate'])
        cmd=command(dict(root='/root',data_root='/data',model='/2b'),'/candidates','/output',2000)
        self.assertEqual(cmd[cmd.index('--batch-size')+1],'4')
        self.assertEqual(cmd[cmd.index('--model')+1],'/2b')

    def test_provenance_rejects_changed_files_and_model(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);model=out/'model';model.mkdir();(model/'w.safetensors').write_bytes(b'weights')
            data=out/'data.json';data.write_text('{}')
            plan=dict(output=str(out),gates=GATES,inputs={str(data):digest(data)},generated={},data_links={},
                      model=str(model),model_files={'w.safetensors':digest(model/'w.safetensors')})
            save(plan,out/'plan.json');validate(out)
            data.write_text('changed')
            with self.assertRaisesRegex(ValueError,'frozen input'):validate(out)
            data.write_text('{}');(model/'extra.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'model/tokenizer'):validate(out)

    def test_analysis_rescue_harm_and_drift_attribution(self):
        c,f,r=self.fixture();rows,_=build_candidates(c,f,r)
        candidates={a:{v['photo_id']:v for v in rows[a]} for a in ARMS}
        cached={'1':prediction('1',['1','2']),'2':prediction('2',['4'])}
        predictions={'control':copy.deepcopy(cached),
                     'union25':{'1':prediction('1',['3','1','2']),'2':prediction('2',['5','4'])}}
        groups=dict(calibration=['1'],test=['2'],all_2000=['1','2']);labels={'1':'3','2':'4'}
        result,drift,attribution,cases=analysis(groups,candidates,predictions,cached,labels)
        metric=result['metrics']['all_2000']['paired']['top1']
        self.assertEqual((metric['gained'],metric['lost'],metric['net']),(1,1,0))
        self.assertEqual(attribution['newly_covered_truth_ranks']['rank1'],1)
        self.assertEqual(attribution['harmed_by_added_winner'],1)
        self.assertEqual(drift['cached_vs_fresh_control_score_absolute_difference']['maximum'],0)
        self.assertFalse(result['decision']['benefit_gate'])
        predictions['union25']['1']['query_text']='different'
        with self.assertRaisesRegex(ValueError,'visual input'):analysis(groups,candidates,predictions,cached,labels)

    def test_report_end_to_end_checks_rankings_and_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);source=out/'source';labels_path=out/'artifacts/train_v0/clean_labels.jsonl'
            write_rows([dict(photo_id='1',item_id='3'),dict(photo_id='2',item_id='4')],labels_path)
            c,f,r=self.fixture();rows,_=build_candidates(c,f,r)
            cached=[prediction('1',['1','2']),prediction('2',['4'])]
            write_rows(cached,source/'raw/predictions_2000.jsonl')
            protocol=dict(model_weights_sha256={'w':'sha'},batch_size=4)
            plan=dict(root=str(out),source=str(source),workers=1,count=2,gates=GATES,
                      baseline_protocol=protocol,objective='test')
            save(plan,out/'plan.json');save(dict(calibration=['1'],test=['2']),out/'split.json')
            for arm in ARMS:
                write_rows(rows[arm],out/'candidates'/(arm+'.jsonl'))
                shard=out/'shards'/arm/'worker_0.jsonl';write_rows(rows[arm],shard)
                preds=cached if arm=='control' else [prediction('1',['3','1','2']),prediction('2',['4','5'])]
                write_rows(preds,out/arm/'worker_0/predictions_2.jsonl')
                save({**protocol,'candidate_sha256':digest(shard)},out/arm/'worker_0/config.json')
            with contextlib.redirect_stdout(io.StringIO()):report(out,plan)
            result=json.loads((out/'comparison.json').read_text())
            self.assertEqual(result['metrics']['all_2000']['paired']['top1']['net'],1)
            self.assertTrue((out/'drift.json').exists());self.assertTrue((out/'attribution.json').exists())
            # A missing scored candidate must fail rather than report a false improvement.
            write_rows([prediction('1',['3']),prediction('2',['4','5'])],out/'union25/worker_0/predictions_2.jsonl')
            with self.assertRaisesRegex(ValueError,'invalid ranking'):report(out,plan)


if __name__=='__main__':unittest.main()
