"""Exercise the live publication, ownership, ledger and retest path in a private workspace."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from astra_evidence import digest
from control_panel.astra import ReviewCenter
from control_panel.session_store import SessionStore
from manual_review_workflow import process_manual_review, discover_session_paths, review_edit_version
from practice_scoring import DIMENSIONS
from test_manual_review_workflow import _event_document, _annotations, _frame


def recording(root, sid, value=3, camera='court1', stroke='Forehand', source=None, signed=True):
    directory = root/'data/analysis_results/control_panel'/sid
    directory.mkdir(parents=True, exist_ok=True)
    video = root/'data/control_uploads'/(sid+'.mp4')
    video.parent.mkdir(exist_ok=True)
    video.write_bytes((source or sid).encode())
    doc = _event_document()
    doc['session'] = dict(session_id=sid, source=str(video), stream_id=camera)
    path = directory/'demo_swing_events.json'
    path.write_text(json.dumps(doc))
    frames = directory/'demo_frames.jsonl'
    frames.write_text(''.join(json.dumps(_frame(n))+'\n' for n in range(20)))
    (directory/'demo_swing_report.html').write_text('<html><head></head><body></body></html>')
    roi = dict(enabled=True, matched=True, stream_id=camera, frame_size=[640,480],
               points=[[0,0],[639,0],[639,479],[0,479]], mirror_view={'polygon':[[0,0],[1,0],[1,1]]})
    manifest = dict(status='completed',session=doc['session'],capture={'roi':roi},
                    artifacts=[dict(role=k,sha256=digest(v)) for k,v in
                               [('source_video',video),('event_snapshot',path),('frame_journal',frames)]])
    (directory/'demo_evidence_manifest.json').write_text(json.dumps(manifest))
    paths = discover_session_paths(directory)
    if signed:
        sign(paths, value, stroke)
    return paths


def sign(paths, value, stroke='Forehand', draft=False):
    annotations = _annotations(draft)
    annotations['source'] = {'session_id':paths['session_dir'].name,'event_json':paths['events'].name}
    item = annotations['events'][0]
    item.update(actual_stroke_type=stroke, contact_review='confirmed',
                coach_review={'verdict':'supported','reviewer':'test','observed_fact':'正面可见','evidence':'F8–F10 正面',
                              'suggestion':'挥拍后回到准备位'},
                practice_review={'ratings':{key:value if key=='contact' else 2 for key in DIMENSIONS},
                                 'confirmed':not draft})
    return process_manual_review(paths, annotations)


class CoachPracticeTests(unittest.TestCase):
    first = 'court_20261001T100000Z_one'
    other = 'court_20261002T100000Z_two'

    def setUp(self):
        probe = patch("control_panel.recording_time.probe_file",return_value=None)
        probe.start()
        self.addCleanup(probe.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.a = recording(self.root, self.first)
        self.b = recording(self.root, self.other, 4)
        self.store = SessionStore(self.root, threading.RLock(), lambda:{})
        self.store.list_sessions()
        self.store.db.create_or_update_player('学员','student')
        self.store.db.create_or_update_player('另一位','another')
        for sid in [self.first, self.other]:
            self.store.db.assign_session_player(sid, 'student')
        self.controller = SimpleNamespace(workspace=self.root, training_history=self.store.history,
            list_sessions=self.store.list_sessions, _session_store=self.store, _notify_change=Mock())
        self.center = ReviewCenter(self.controller)
        self.addCleanup(self.center.pool.shutdown)

    def view(self, sid=None):
        return self.center.request(dict(operation='state',session_id=sid or self.first,include_practice=True))['practice']

    def queue(self):
        return self.center.request(dict(operation='coach_queue'))['tasks']

    def new(self):
        view = self.view()
        self.assertFalse(view['reason'], view)
        return dict(operation='signed_plan', session_id=self.first, binding=view['binding'],
                    event_id=1, focus='contact', conditions='定点喂球', drill='在标记前击球', goal='观察拍面位置')

    def plan(self):
        return self.center.request(self.new())['practice']['plans'][0]

    def compare(self, plan):
        return dict(operation='signed_retest', session_id=self.first, binding=plan['binding'], plan_id=plan['plan_id'],
                    seq=plan['seq'], target=self.other, target_binding=self.view(self.other)['binding'],
                    practice_note='练习十次', same_conditions=True, follow_up='continue')

    def test_signed_comparison_persists_and_never_updates_evidence(self):
        before = [digest(p['state']) for p in (self.a,self.b)]
        plan = self.plan()
        self.assertEqual(plan['before'],3)
        self.assertEqual(plan['targets'][0]['median'],4)
        self.assertEqual(self.queue()[0]['ready'],1)
        req = self.compare(plan)
        result = self.center.request(dict(req,after=5,before=0))['practice']['plans'][0]
        self.assertEqual(result['results'][0]['after'],4)
        self.assertEqual(result['status'],'continue')
        self.assertEqual(len(result['targets']),0)
        with self.assertRaises(ValueError):
            self.center.request(req)
        fresh = SessionStore(self.root, threading.RLock(), lambda:{})
        rows = fresh.growth('student')['sessions']
        comparison = rows[-1]['retests'][0]
        self.assertEqual((comparison['source'],comparison['n_before'],comparison['n_after']), ('manual',1,1))
        self.assertEqual((comparison['before'],comparison['after']), (3,4))
        self.assertEqual(comparison['target_timestamp'], rows[0]['training_timestamp'])
        clips = self.center.request(dict(operation='practice_clips', session_id=rows[-1]['session_id'],
            revision_id=rows[-1]['version_id'], target=comparison['target'], case=comparison['position'],
            plan_id=comparison['plan_id'], binding=comparison['binding']))
        self.assertEqual([clips[k][0]['rating'] for k in ('before','after')], [3,4])
        self.assertEqual(self.view()['impact']['signed_plans'],1)
        self.assertEqual(self.view(self.other)['impact']['comparisons'],1)
        self.assertEqual(before,[digest(p['state']) for p in (self.a,self.b)])
        self.center.request(dict(req,operation='signed_close',seq=1))
        self.assertFalse(self.queue())
        self.assertEqual(len(self.store.growth('student')['sessions'][-1]['retests']),1)

    def test_editor_token_checked_under_publication_lock_and_never_saved(self):
        version = self.center.state(self.first)['edit_version']
        report = str(self.a['report'].relative_to(self.root))
        opened = self.store.manual_review_state(report)
        self.assertEqual(opened['edit_version'], version)
        self.assertNotIn('edit_version', json.loads(self.a['state'].read_text()))
        data = json.loads(self.a['annotations'].read_text())
        data['_expected_edit_version'] = version
        result = process_manual_review(self.a, data)
        self.assertEqual(result['edit_version'],review_edit_version(self.a))
        self.assertNotEqual(result['edit_version'],version)
        newest = self.store.manual_review_state(report)
        self.assertEqual(newest['edit_version'], result['edit_version'])
        self.assertEqual(newest['publication_id'], result['publication_id'])
        original = digest(self.a['state'])
        with self.assertRaisesRegex(ValueError, '其他页面更新'):
            process_manual_review(self.a, data)
        self.assertEqual(original, digest(self.a['state']))
        self.assertNotIn('_expected_edit_version', self.a['annotations'].read_text())

    def test_adjustment_propagates_and_reverts_if_its_evidence_changes(self):
        req = dict(self.compare(self.plan()),follow_up='adjust')
        with self.assertRaises(ValueError):
            self.center.request(req)
        new = '用两组定点喂球练习'
        plan = self.center.request(dict(req,adjustment=new))['practice']['plans'][0]
        self.assertEqual((plan['status'],plan['drill'],plan['original_drill']),('adjust',new,'在标记前击球'))
        self.assertEqual(self.queue()[0]['drill'],new)
        row = self.store.growth('student')['sessions'][-1]
        self.assertEqual(row['drills'][0]['drill'],new)
        self.assertEqual(row['retests'][0]['target_position'],1)
        sign(self.b,2)
        self.assertEqual(self.queue()[0]['drill'],'在标记前击球')

    def test_comparison_clips_only_from_eligible_signed_series(self):
        req = self.compare(self.plan())
        inspect = dict(req,operation='practice_clips')
        for invalid in [dict(plan_id='none'),dict(target_binding='stale'),dict(binding='other'),dict(target=self.first)]:
            with self.assertRaises(ValueError):
                self.center.request(dict(inspect,**invalid))
        clips = self.center.request(inspect)
        self.assertEqual(clips['before'],[dict(position=1,rating=3,start=1,contact=9,end=16)])
        self.assertEqual(clips['after'][0]['rating'],4)
        self.center.request(dict(req,follow_up='complete'))
        del inspect['target_binding']
        self.assertEqual(self.center.request(inspect),clips)
        self.store.db.assign_session_player(self.other,'another')
        with self.assertRaises(ValueError):
            self.center.request(inspect)

    def test_mixed_manual_recordings_keep_each_pending_step_alongside_the_signed_drill(self):
        ann = json.loads(self.a['annotations'].read_text())
        ann['events'].append(dict(annotation_id='missed',source_event_id=None,valid_hit=True,
            actual_stroke_type='Backhand', count_correct=False,needs_review=False,
            frames=dict(start=17,contact=18,end=19),issue_tags=['missed_event'],note=''))
        process_manual_review(self.a, ann)
        self.plan()
        tasks = {t['kind']:t for t in self.queue()}
        self.assertEqual(tasks['practice']['ready'],1)
        self.assertEqual(tasks['signed_missing']['contacts'],1)
        ann['events'][1]['contact_review']='confirmed'
        process_manual_review(self.a, ann)
        current = next(t for t in self.queue() if t['kind']=='signed_missing')
        self.assertEqual((current['contacts'],current['grades']),(0,1))
        ann['events'][1]['contact_review']='uncertain'
        process_manual_review(self.a, ann)
        self.assertNotIn('signed_missing',[t['kind'] for t in self.queue()])

    def test_reference_coverage_scopes_current_review_and_never_invents_pts(self):
        payload = dict(operation='reference_coverage',player_id='student')
        report = self.center.request(payload)
        self.assertEqual((report['pending'],report['skipped'],report['total']),(0,0,2))
        group = report['groups'][0]
        self.assertEqual((group['recordings'],group['method']),(2,'unspecified'))
        forehand = group['rows'][0]
        self.assertEqual((forehand['reference'],forehand['confirmed'],forehand['timed']),(2,2,0))
        self.assertIsNone(forehand['mean_error_ms'])
        self.assertFalse(report['accuracy_validated'])
        sign(self.b,4,draft=True)
        after = self.center.request(payload)
        self.assertEqual((after['pending'],after['groups'][0]['recordings']),(1,1))
        self.store.db.assign_session_player(self.first,'another')
        self.assertFalse(self.center.request(payload)['groups'])

    def test_legacy_references_must_reproduce_archived_pairs_and_stay_separate(self):
        for i in (1,2):
            sid = f'court_20261003T10000{i}Z_legacy'
            paths = recording(self.root,sid)
            state = json.loads(paths['state'].read_text())
            snapshot = paths['session_dir']/'manual_review_revisions'/(state['publication_id']+'.json')
            record = json.loads(snapshot.read_text())
            state.pop('source_event_sha256')
            state.pop('source_frames_sha256')
            if i == 2:
                state['evaluation']['summary']['false_positive_count'] += 1
            record['documents']['state'] = state
            paths['state'].write_text(json.dumps(state))
            snapshot.write_text(json.dumps(record))
            self.store.list_sessions()
            self.store.db.assign_session_player(sid,'student')
        result = self.center.request(dict(operation='reference_coverage',player_id='student'))
        self.assertEqual(result['skip_reasons'],{'unverified':1})
        self.assertEqual([(g['legacy'],g['recordings']) for g in result['groups']],[(False,2),(True,1)])
        self.assertEqual(result['groups'][1]['rows'][0]['timed'],0)

    def test_reference_breakdown_misses_extras_and_wrong_types_are_distinct(self):
        from control_panel.reference_summary import reference_rows, _method
        data, ann = _event_document(), _annotations(False)
        ann['events'][0]['contact_review']='confirmed'
        ann['events'].append(dict(annotation_id='two',actual_stroke_type='Serve',valid_hit=True,
                                  frames=dict(start=110,contact=135,end=160),contact_review='uncertain'))
        data['events'].append(dict(event_id=2,stroke_type='Volley',start_frame=220,contact_frame=230,end_frame=240))
        rows, excluded = reference_rows(data,ann,{8:0,9:.047})
        self.assertEqual(excluded,0)
        self.assertEqual(rows['Serve']['missed'],1)
        self.assertEqual(rows['Serve']['uncertain'],1)
        self.assertEqual(rows['Volley']['extra'],1)
        self.assertEqual(rows['Backhand']['different'],1)
        self.assertEqual(rows['Backhand']['missed'],0)
        self.assertEqual(rows['Forehand']['extra'],0)
        self.assertEqual(rows['Backhand']['error_ms'],47)
        data['events'][0]['stroke_type']='Unknown'
        ann['events'][0]['contact_review']='unreviewed'
        ambiguous,_ = reference_rows(data,ann,{8:0,9:.047})
        self.assertEqual(ambiguous['Backhand']['unresolved'],1)
        self.assertEqual(ambiguous['Backhand']['unreviewed'],1)
        self.assertEqual(ambiguous['Backhand']['timed'],0)
        ann['source'].update(reference_method='independent_annotation',model_predictions_visible=False)
        self.assertEqual(_method(ann),'declared_blind')
        ann['events'][0]['annotation_origin']='model_assisted_review'
        self.assertEqual(_method(ann),'assisted')
        ann['timeline_review_complete']=False
        with self.assertRaises(ValueError):
            reference_rows(data,ann,{})

    def test_in_place_media_replacement_retires_comparison_without_service_restart(self):
        req = self.compare(self.plan())
        self.center.request(dict(req, follow_up='complete'))
        self.assertFalse(self.queue())
        video = self.root/'data/control_uploads'/(self.other+'.mp4')
        original = video.read_bytes()
        video.write_bytes(b'replaced')
        stale = self.view()['plans'][0]
        self.assertTrue(stale['results'][0]['stale'])
        self.assertTrue(stale['targets'][0]['reason'])
        self.assertFalse(self.store.growth('student')['sessions'][-1]['retests'])
        video.write_bytes(original)
        self.assertFalse(self.view()['plans'][0]['results'][0]['stale'])
        self.assertFalse(self.queue())

    def test_incompatible_invalid_and_concurrent_requests(self):
        new = self.new()
        for change in [dict(conditions=' '),dict(drill=''),dict(focus='total'),dict(event_id=True),
                       dict(binding='old'),dict(goal='a'*501),dict(event_id=8)]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.center.request(dict(new,**change))
        plan = self.plan()
        with self.assertRaises(ValueError):
            self.center.request(new)
        req = self.compare(plan)
        for change in [dict(same_conditions=1),dict(target=self.first),dict(target='../oops'),dict(seq=False),
                       dict(practice_note='  '),dict(follow_up='bad'),dict(target_binding='stale')]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.center.request(dict(req,**change))
        sign(self.b,2)
        with self.assertRaises(ValueError):
            self.center.request(req)
        self.assertEqual(self.view()['plans'][0]['targets'][0]['median'],2)
        self.assertFalse(self.view()['plans'][0]['results'])

    def test_new_signed_baseline_can_reuse_only_text_and_must_be_confirmed_again(self):
        original = self.plan()
        self.center.request(self.compare(original))
        sign(self.a,5)
        past = self.view()['plans'][0]
        self.assertEqual(past['restart'],dict(position=1,event_id=1))
        self.assertTrue(past['stale'])
        self.assertTrue(past['results'][0]['stale'])
        self.assertEqual([t['kind'] for t in self.queue()],['rebuild'])
        self.assertFalse(self.store.growth('student')['sessions'][-1]['retests'])
        with self.assertRaises(ValueError):
            self.center.request(dict(self.compare(original),binding=self.view()['binding'],seq=past['seq']))
        new = self.plan()
        self.assertEqual((new['before'],new['results']),(5,[]))
        self.assertNotEqual(original['plan_id'],new['plan_id'])
        self.assertEqual([t['kind'] for t in self.queue()],['practice'])
        sign(self.a,2)
        self.assertEqual([t['kind'] for t in self.queue()],['rebuild'])
        self.center.request(dict(operation='signed_close',session_id=self.first,binding=self.view()['binding'],
            plan_id=new['plan_id'],seq=0,practice_note='改为其他训练目标'))
        self.assertFalse(self.queue())

    def test_revised_stroke_cannot_reuse_a_signed_drill(self):
        self.plan()
        sign(self.a,4,stroke='Serve')
        self.assertFalse(self.view()['plans'][0].get('restart'))
        self.assertFalse(self.queue())

    def test_publication_change_and_reassignment_exclude_stale_scores(self):
        plan = self.plan()
        req = self.compare(plan)
        self.center.request(dict(req,follow_up='complete'))
        self.assertFalse(self.queue())
        self.assertFalse(self.store.growth('student')['sessions'][-1]['drills'])
        self.store.db.assign_session_player(self.other,'another')
        self.assertTrue(self.view()['plans'][0]['results'][0]['stale'])
        self.assertFalse(self.store.growth('student')['sessions'][0]['retests'])
        self.store.db.assign_session_player(self.other,'student')
        sign(self.b,5)
        self.assertTrue(self.view()['plans'][0]['results'][0]['stale'])
        self.assertFalse(self.store.growth('student')['sessions'][-1]['retests'])
        self.assertEqual(self.queue()[0]['ready'],1)
        sign(self.a,2)
        self.assertEqual(self.view()['plans'][0]['status'],'stale')
        self.assertFalse(self.queue())
        self.store.db.assign_session_player(self.first,'another')
        self.assertFalse(self.view()['plans'])
        with self.assertRaises(ValueError):
            self.center.request(req)

    def test_filter_wrong_camera_stroke_draft_and_missing_source(self):
        plan = self.plan()
        req = self.compare(plan)
        for options, reason in [({'camera':'court2'},'标定'), ({'stroke':'Serve'},'同动作'),
                                ({'signed':False},'签署')]:
            if not options.get('signed',True):
                sign(self.b,4,draft=True)
            else:
                recording(self.root,self.other,4,**options)
            self.assertIn(reason,self.view()['plans'][0]['targets'][0]['reason'])
            with self.assertRaises(ValueError):
                self.center.request(req)
        self.assertIn('editor', [t['kind'] for t in self.queue()])
        self.b['events'].unlink()
        self.assertFalse(self.view()['plans'][0]['targets'])
        self.assertEqual(self.store.growth('student')['unindexed'],1)

    def test_same_source_and_earlier_recordings_are_not_candidates(self):
        for sid, source in [('court_20260930T100000Z_old',None),('court_20261003T100000Z_dup',self.other)]:
            recording(self.root,sid,4,source=source)
            self.store.list_sessions()
            self.store.db.assign_session_player(sid,'student')
        plan = self.plan()
        self.assertEqual(len(plan['targets']),1)
        self.assertEqual(plan['targets'][0]['session_id'],'court_20261003T100000Z_dup')
        self.assertTrue(self.view(self.other)['reason'])

    def test_unbound_and_changed_original_do_not_write(self):
        new = self.new()
        self.store.db.assign_session_player(self.first,'default')
        self.assertIn('归属',self.view()['reason'])
        with self.assertRaises(ValueError):
            self.center.request(new)
        self.store.db.assign_session_player(self.first,'student')
        (self.root/'data/control_uploads'/(self.first+'.mp4')).write_bytes(b'replaced')
        with self.assertRaises(ValueError):
            self.center.request(new)
