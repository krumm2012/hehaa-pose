"""Offline regression for the opt-in video, event revision, post-review and retest chain."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_auto_calibrate_manual_review as fixture
from astra_evidence import cases_for, digest, read_session
from astra_protocol import PROMPTS
from astra_review import event_version, feedback, run_review, snapshot, train
from ball_observation_contract import selected_ball_observation
from control_panel.astra import ReviewCenter
from control_panel.effective_events import load_effective_event_revision
from practice_scoring import DIMENSIONS


class AstraReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / 'data/analysis_results/control_panel'
        self.paths, self.video, self.manifest = self.make_source('first')
        self.directory = self.paths['session_dir']
        self.session = dict(player_id='p', session_id='first', timestamp=1)
        self.target = dict(player_id='p', session_id='second', timestamp=2)
        self.controller = SimpleNamespace(workspace=self.root, training_history=Mock(hidden_session_ids=lambda: []),
                                          list_sessions=lambda: [self.session, self.target], _notify_change=Mock())
        self.center = ReviewCenter(self.controller)
        self.addCleanup(self.center.pool.shutdown)
        self.steps = []
        self.rating = 3
        images = patch('astra_review.visual_evidence', side_effect=lambda *args: {i:(str(i), 'jpeg') for i in args[-1]})
        images.start()
        self.addCleanup(images.stop)

    def make_source(self, sid, video=None, stream='court1'):
        directory = self.folder / sid
        directory.mkdir(parents=True)
        paths, doc, records = fixture.AutoCalibrateManualReviewTests()._build_session(directory)
        source = self.root / ('data/control_uploads/' + sid + '.mp4')
        source.parent.mkdir(exist_ok=True)
        source.write_bytes((video or sid).encode())
        doc['session'] = dict(session_id=sid, source=str(source), stream_id=stream)
        doc['events'][0]['contact_status'] = 'confirmed'
        doc['events'][0]['impact_freeze_path'] = 'stale.jpg'
        paths['events'].write_text(json.dumps(doc))
        for r in records:
            n = r['frame_id']
            r.update(session_id=sid, source_time=dict(source_frame_id=n, timestamp_seconds=n/25,
                                                     basis='media_pts', quality='reported', source_kind='video_file'))
            r['ball_observation'] = selected_ball_observation(
                dict(observed=True, source_frame_id=n, position=r['ball'], model_confidence=.9,
                     source='model_detection'), n)
        paths['frames'].write_text(''.join(json.dumps(row)+'\n' for row in records))
        refs = dict(source_video=source, event_snapshot=paths['events'], frame_journal=paths['frames'])
        roi = dict(enabled=True, matched=True, stream_id=stream, points=[[1,2]], mirror_view={'polygon': [[1,2]]})
        manifest = directory / 'demo_evidence_manifest.json'
        manifest.write_text(json.dumps(dict(status='completed', session=doc['session'], capture={'roi':roi},
                                            artifacts=[dict(role=k, sha256=digest(p)) for k,p in refs.items()])))
        return paths, source, manifest

    def provider(self, prompt, facts, schema, images):
        self.assertNotIn(str(self.root), json.dumps(facts))
        self.assertNotIn('source_event_id', json.dumps(facts))
        stage = next(name for name,value in PROMPTS.items() if value == prompt)
        self.steps.append(stage)
        rows = []
        for row in facts['cases']:
            k = row['case']
            valid = k == 1
            ref = 24 if valid else 66
            if stage == 'calibration':
                self.assertIn(ref, row['frames'])
                rows.append(dict(case=k, verdict='valid' if valid else 'invalid', stroke='Forehand',
                                 start=row['original'][0], contact=24 if valid else None, end=row['original'][2],
                                 evidence=[ref,row['original'][0]], observation='时序可见', view_conflict=False))
            elif stage == 'coaching':
                dims = {key:dict(rating=self.rating if key=='contact' and valid else None,
                                 evidence=[ref], observation='可见' if valid else '不适用') for key in DIMENSIONS}
                rows.append(dict(case=k, dimensions=dims, focus='contact' if valid else 'none',
                                 drill='练习', check='下一次观察', limitation='二维'))
            else:
                rows.append(dict(case=k, calibration='support', coaching='support', evidence=[ref], reason='对照'))
        return {'reviews':rows}, {'model':'gpt-6.3-astra'}

    def run_sample(self, directory=None):
        return run_review(directory or self.directory, transport=self.provider)

    def edit(self, state, action, **kwargs):
        return feedback(self.directory, dict(revision_id=state['revision_id'], case=1, action=action,
                                            reviewer='test', note='复核记录', evidence_frame=24, **kwargs))

    def test_real_candidates_recompute_and_reuse(self):
        raw = digest(self.paths['events'])
        state = self.run_sample()
        self.assertEqual(self.steps, ['calibration','coaching','audit'])
        self.assertEqual(len(state['events']), 1)
        event = state['events'][0]
        self.assertEqual((event['contact_frame'],event['stroke_type'],event['contact_status']), (24,'Forehand','candidate'))
        self.assertTrue(event['phase_counts'])
        self.assertNotIn('impact_freeze_path', event)
        self.assertNotIn('human_contact_review', event)
        self.assertEqual(self.run_sample()['revision_id'], state['revision_id'])
        self.assertEqual(len(self.steps), 3)
        self.assertEqual(digest(self.paths['events']), raw)
        self.assertEqual(load_effective_event_revision(self.paths['events'])['events'][0]['contact_frame'], 24)

    def test_four_actions_and_concurrent_update(self):
        state = self.run_sample()
        confirmed = self.edit(state, 'confirm')
        self.assertEqual(confirmed['items'][0]['status'], 'human_confirmed')
        with self.assertRaisesRegex(ValueError, '版本'):
            self.edit(state, 'reject')
        updated = self.edit(confirmed, 'correct', start=10, contact=23, end=40, stroke='Backhand',
                            valid=True, suggestion='回位')
        self.assertEqual(updated['events'][0]['contact_frame'], 23)
        self.assertNotIn('astra_coaching', updated['events'][0])
        self.assertEqual(updated['events'][0]['post_review']['suggestion'], '回位')
        rejected = self.edit(updated, 'reject')
        self.assertEqual(rejected['events'][0]['contact_frame'], 28)
        uncertain = self.edit(rejected, 'insufficient')
        self.assertFalse(uncertain['items'][0]['advice_active'])
        self.assertEqual(len(list((self.directory/'astra_revisions').glob('*.json'))), 5)

    def test_alternating_retest_seeks_cache_both_timelines_but_recheck_changed_evidence(self):
        self.controller._file_stamp = lambda p: (p, p.stat().st_mtime_ns, p.stat().st_size)
        paths, other, _ = self.make_source('second')
        self.make_source('third')
        with patch('control_panel.astra.read_session', wraps=read_session) as validate:
            for _ in range(3):
                self.assertEqual(self.center.source('first')[0], self.video)
                self.assertEqual(self.center.source('second')[0], other)
            self.assertEqual(validate.call_count, 2)
            self.center.source('third')
            self.center.source('first')
            self.assertEqual(validate.call_count, 4)
            self.video.write_bytes(b'replaced')
            with self.assertRaisesRegex(ValueError, '不匹配'):
                self.center.source('first')
            self.center.source('second')
            paths['frames'].write_text('')
            with self.assertRaisesRegex(ValueError, '不匹配'):
                self.center.source('second')

    def test_missing_binding_and_replaced_inputs(self):
        self.video.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.run_sample()
        self.video.write_bytes(b'first')
        self.run_sample()
        self.manifest.write_text(self.manifest.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, '过期'):
            snapshot(self.directory)
        self.assertIsNone(load_effective_event_revision(self.paths['events']))

    def test_draft_blocks_ai_and_concurrent_publication(self):
        def progress(stage):
            if 'coaching' in stage:
                self.paths['annotations'].write_text('{}')
        with self.assertRaisesRegex(ValueError, '已更新'):
            run_review(self.directory, progress, self.provider)
        self.assertIsNone(snapshot(self.directory))
        with self.assertRaisesRegex(ValueError, '人工'):
            self.run_sample()

    def test_abstention_keeps_original(self):
        def conflict(*args):
            data, meta = self.provider(*args)
            if self.steps[-1] == 'audit':
                data['reviews'][0]['calibration'] = 'conflict'
            return data, meta
        state = run_review(self.directory, transport=conflict)
        self.assertEqual(state['items'][0]['priority'], 'required')
        self.assertEqual(state['events'][0]['contact_frame'], 28)
        self.assertNotIn('astra_coaching', state['events'][0])

    def test_bad_provider_payload_never_publishes(self):
        for stage, field, value in [('calibration','contact',99), ('calibration','case',2),
                                    ('audit','evidence',[99]), ('coaching','human_confirmed',True)]:
            def invalid(*args):
                data, meta = self.provider(*args)
                if self.steps[-1] == stage:
                    data['reviews'][0][field] = value
                return data, meta
            with self.subTest(field=field), self.assertRaises(ValueError):
                run_review(self.directory, transport=invalid)
            self.assertIsNone(snapshot(self.directory))

    def test_recovered_ball_or_missing_racket_cannot_anchor(self):
        _, doc, records, _, times, _ = read_session(self.directory)
        self.assertIn(24, cases_for(doc, records, times)[0]['candidates'])
        records[24]['ball_observation']['is_recovered'] = True
        self.assertNotIn(24, cases_for(doc, records, times)[0]['candidates'])
        records[24]['ball_observation']['is_recovered'] = False
        records[24].update(racket=None, rackets=[])
        self.assertNotIn(24, cases_for(doc, records, times)[0]['candidates'])

    def test_retest_history_guard_and_staleness(self):
        state = self.run_sample()
        self.make_source('second')
        self.rating = 4
        other = self.run_sample(self.folder/'second')
        req = dict(session_id='first', case=1, revision_id=state['revision_id'])
        plan = self.center.request(dict(req, operation='plan', conditions='固定喂球'))
        self.assertEqual(event_version(snapshot(self.directory)), event_version(state))
        req.update(operation='retest', revision_id=plan['revision_id'], same_conditions=True,
                   practice_note='固定喂球十次', target='second', follow_up='continue')
        for target in [self.session, dict(self.target, player_id='q'), dict(self.target,timestamp=0)]:
            with self.assertRaises(ValueError):
                train(self.directory, req, self.session, target)
        with self.assertRaises(ValueError):
            self.center.request(dict(req, same_conditions=False))
        self.session['recorded_at'] = 20
        self.target['recorded_at'] = 10
        with self.assertRaises(ValueError):
            self.center.request(req)
        self.target.update(recorded_at=30, timestamp=0)
        result = self.center.request(req)['items'][0]['training']['results'][0]
        self.assertEqual((result['delta'],result['follow_up'],result['stale']), (1,'continue',False))
        self.target['index_status'] = 'deferred'
        self.assertEqual(self.center.state('first')['items'][0]['training']['results'], [{'stale': True}])
        self.target['index_status'] = 'ready'
        self.assertFalse(self.center.state('first')['items'][0]['training']['results'][0]['stale'])
        self.target['recorded_at'] = 10
        self.assertTrue(self.center.state('first')['items'][0]['training']['results'][0]['stale'])
        self.target['recorded_at'] = 30
        self.target['player_id'] = 'q'
        self.assertTrue(self.center.state('first')['items'][0]['training']['results'][0]['stale'])
        self.target['player_id'] = 'p'
        feedback(self.folder/'second', dict(revision_id=other['revision_id'], case=1, action='reject',
                                             evidence_frame=24, reviewer='test', note='新判断'))
        self.assertTrue(self.center.state('first')['items'][0]['training']['results'][0]['stale'])

    @patch('control_panel.recording_time.probe_file',return_value=None)
    def test_ai_queue_uses_current_owner_and_hides_completed_retest(self, _probe):
        import threading
        from control_panel.session_store import SessionStore
        source, target = 'court_20261001T100000Z_one', 'court_20261002T100000Z_two'
        a = self.make_source(source)[0]
        b = self.make_source(target)[0]
        initial = self.run_sample(a['session_dir'])
        self.rating = 4
        subsequent = self.run_sample(b['session_dir'])
        store = SessionStore(self.root, threading.RLock(), lambda:{})
        store.list_sessions()
        for player in ('student', 'someone_else'):
            store.db.create_or_update_player(player,player)
        for sid in (source,target):
            store.db.assign_session_player(sid,'student')
        self.controller._session_store = store
        self.controller.list_sessions = store.list_sessions
        self.controller.training_history = store.history
        req = dict(session_id=source,case=1,include_practice=True,revision_id=initial['revision_id'])
        state = self.center.request(dict(req,operation='plan',conditions='固定喂球'))
        def tasks():
            return [t for t in self.center.request({'operation':'coach_queue'})['tasks']
                    if t['session_id']==source and t['kind']=='practice']
        self.assertEqual(tasks()[0]['ready'],1)
        self.assertEqual(state['practice']['ai_targets']['1'][0]['median'],4)
        req.update(operation='retest',target=target,target_revision=event_version(subsequent),
                   same_conditions=True,practice_note='固定喂球十次',follow_up='complete',revision_id=state['revision_id'])
        clips = self.center.request(dict(req,operation='practice_clips'))
        self.assertEqual(clips['source'],'ai')
        self.assertEqual(clips['after'][0]['contact'],24)
        self.assertEqual(clips['before'][0]['rating'],3)
        result = self.center.request(req)
        self.assertEqual(self.center.request(dict(req,operation='practice_clips',revision_id=result['revision_id'])),clips)
        self.assertFalse(result['practice']['ai_targets']['1'])
        self.assertFalse(tasks())
        first = next(r for r in store.growth('student')['sessions'] if r['session_id']==source)
        self.assertFalse(first['drills'])
        self.assertEqual(first['retests'][0]['after'],4)
        self.assertEqual(self.center.request(dict(operation='state',session_id=target,include_practice=True))
                         ['practice']['impact']['comparisons'],1)
        with self.assertRaises(ValueError):
            self.center.request(dict(req,revision_id=result['revision_id']))
        store.db.assign_session_player(source,'someone_else')
        self.assertEqual(self.center.state(source)['items'][0]['training'],{'stale':True})
        store.db.assign_session_player(source,'student')
        from test_coach_practice import sign
        sign(a,2)
        signed = self.center.request(dict(operation='state',session_id=source,include_practice=True))
        self.assertEqual(signed['practice']['signed'][0]['ratings']['contact'],2)
        self.assertEqual(signed['practice']['previous_drills']['1'],dict(drill='练习',check='下一次观察',
                               conditions='固定喂球',focus='contact',stroke='Forehand'))
        self.assertFalse(signed['practice']['plans'])
        store.db.assign_session_player(source,'someone_else')
        reassigned = self.center.request(dict(operation='state',session_id=source,include_practice=True))
        self.assertFalse(reassigned['practice']['previous_drills'])

    def test_retest_forbids_reuploads_and_changed_camera(self):
        state = self.run_sample()
        plan = train(self.directory, dict(case=1, revision_id=state['revision_id'],conditions='练习'), self.session)
        for sid, clip, stream in [('copy','first','court1'),('moved','moved','court2')]:
            self.make_source(sid, clip, stream)
            self.run_sample(self.folder/sid)
            with self.assertRaisesRegex(ValueError, '同机位'):
                train(self.directory, dict(case=1, revision_id=plan['revision_id'], practice_note='练习',
                                           same_conditions=True), self.session, dict(self.target, session_id=sid))

    def test_center_requires_opt_in_and_coalesces_jobs(self):
        with self.assertRaises(ValueError):
            self.center.request(dict(operation='start',session_id='first'))
        with patch('control_panel.astra.configured', return_value=True), patch.object(self.center.pool,'submit') as submit:
            self.center.start('first')
            self.center.start('first')
            submit.assert_called_once()
        self.controller.training_history.hidden_session_ids = lambda: ['first']
        for sid in ('first','../first','.'):
            with self.assertRaises(ValueError):
                self.center.state(sid)

    def test_reassess_uses_locked_frames_and_new_side_without_personal_text(self):
        from astra_review import reassess, current_coach
        changed = self.edit(self.run_sample(), 'correct', start=12, contact=23, end=37, stroke='Backhand',
                            valid=True, suggestion='private')
        self.assertEqual(self.center.state('first')['pending'], [1])
        self.rating = 4
        def provider(prompt, facts, schema, images):
            row = facts['cases'][0]
            self.assertEqual((row['start'], row['contact'], row['end'], row['stroke']), (12,23,37,'Backhand'))
            self.assertTrue({12,23,24,37} <= set(row['frames']))
            self.assertTrue(all(12 <= i <= 37 for i in row['frames']))
            for text in ('private','复核记录',str(self.root)):
                self.assertNotIn(text, json.dumps(facts,ensure_ascii=False))
            return self.provider(next(p for p in PROMPTS.values() if prompt.startswith(p)), facts, schema, images)
        result = reassess(self.directory, changed['revision_id'], transport=provider)
        row = result['items'][0]
        self.assertTrue(row['advice_active'])
        self.assertEqual(self.steps[3:], ['coaching','audit'])
        self.assertEqual(row['human'], changed['items'][0]['human'])
        self.assertEqual(row['coaching']['dimensions']['contact']['rating'], 3)
        self.assertEqual(current_coach(row)['dimensions']['contact']['rating'], 4)
        self.assertEqual(self.center.state('first')['pending'], [])
        self.assertEqual(result['events'][0]['contact_frame'], 23)
        self.assertNotIn('human_practice_score', result['events'][0])
        with self.assertRaisesRegex(ValueError,'没有待重评'):
            reassess(self.directory,result['revision_id'],transport=provider)
        with self.assertRaisesRegex(ValueError,'版本'):
            reassess(self.directory,changed['revision_id'],transport=provider)
        plan = train(self.directory,dict(case=1,revision_id=result['revision_id'],conditions='反手'),self.session)
        self.assertEqual(plan['items'][0]['training']['stroke'],'Backhand')
        self.assertEqual(plan['items'][0]['training']['baseline'][0]['rating'],4)
        unchanged = self.edit(plan, 'correct', start=12, contact=23, end=37, stroke='Backhand',
                              valid=True, suggestion='private')
        self.assertEqual(unchanged['revision_id'], plan['revision_id'])
        self.assertEqual(self.center.state('first')['pending'], [])
        new=self.edit(plan,'correct',start=12,contact=24,end=37,stroke='Backhand',valid=True)
        self.assertNotIn('reassessment',new['items'][0])
        self.assertNotIn('training',new['items'][0])

    def test_reassessment_conflict_and_failed_audit_cannot_change_anchors(self):
        from astra_review import reassess
        state = self.edit(self.run_sample(), 'correct', start=12,contact=23,end=37,stroke='Forehand',valid=True)
        revision=state['revision_id']
        def provider(prompt, facts, schema, images):
            data,meta=self.provider(next(p for p in PROMPTS.values() if prompt.startswith(p)),facts,schema,images)
            if self.steps[-1]=='audit':
                if fail:
                    raise RuntimeError('timeout')
                data['reviews'][0]['calibration']='uncertain'
            return data,meta
        fail=True
        with self.assertRaisesRegex(RuntimeError,'timeout'):
            reassess(self.directory,revision,transport=provider)
        self.assertEqual(snapshot(self.directory)['revision_id'],revision)
        fail=False
        result=reassess(self.directory,revision,transport=provider)
        self.assertEqual(result['events'][0]['contact_frame'],23)
        self.assertFalse(result['items'][0]['advice_active'])
        self.assertNotIn('astra_coaching',result['events'][0])

    def test_concurrent_edit_prevents_second_call_and_publish(self):
        from astra_review import reassess
        state = self.edit(self.run_sample(), 'correct', start=12,contact=23,end=37,stroke='Forehand',valid=True)
        def provider(prompt,facts,schema,images):
            self.edit(state,'reject')
            return self.provider(PROMPTS['coaching'],facts,schema,images)
        with self.assertRaisesRegex(ValueError,'审核已变化'):
            reassess(self.directory,state['revision_id'],transport=provider)
        self.assertEqual(self.steps[3:],['coaching'])
        self.assertEqual(snapshot(self.directory)['items'][0]['human']['action'],'reject')

    def test_report_routes_and_explicit_reassessment(self):
        from control_panel.report_workbench import report_session, report_mode, archive_view, workbench_url
        p = self.paths['report']
        (self.root/'astra.html').write_text('workbench')
        before = p.read_bytes()
        self.assertEqual(report_session(self.controller,p),'first')
        manifest = self.manifest.read_bytes()
        self.manifest.unlink()
        self.assertIsNone(report_session(self.controller, p))
        self.assertEqual(report_session(self.controller, p, 'snapshot'), 'first')
        self.manifest.write_bytes(manifest)
        self.assertIsNone(report_session(self.controller,p.with_name('other_swing_report.html')))
        self.assertEqual(workbench_url('first'),'/astra?session_id=first')
        html='<html><head></head><body>original</body></html>'
        readonly=archive_view(html,'first',report_mode('/report?view=snapshot'))
        self.assertIn("script-src 'none'",readonly)
        self.assertNotIn('review_import.js',readonly)
        self.assertNotIn('review_navigation.js',readonly)
        self.assertIn('review_navigation.js',archive_view(html,'first','editor'))
        self.assertIn('review_import.js',archive_view(html,'first','editor'))
        live = html.replace('original', '<script>loadManualReviewState();</script>')
        self.assertIn('window.workbenchReviewReady = loadManualReviewState();', archive_view(live,'first','editor'))
        self.assertNotIn('workbenchReviewReady', archive_view(live,'first','snapshot'))
        self.assertEqual(p.read_bytes(),before)
        self.assertEqual(self.center.state('first')['source'],'raw')
        state=self.edit(self.run_sample(),'correct',start=12,contact=23,end=37,stroke='Forehand',valid=True)
        data=self.center.state('first')
        self.assertEqual(data['events'][0]['contact_frame'],23)
        self.assertEqual(data['event_revision_id'],event_version(state))
        payload=dict(operation='reassess',session_id='first',revision_id=state['revision_id'])
        with self.assertRaisesRegex(ValueError,'确认'):
            self.center.request(payload)
        with patch('control_panel.astra.configured',return_value=True), patch.object(self.center.pool,'submit') as submit:
            self.center.request(dict(payload,send_frames=True))
            self.center.request(dict(payload,send_frames=True))
            submit.assert_called_once_with(self.center._run,'first',state['revision_id'])
        self.paths['annotations'].write_text('{}')
        self.assertEqual(self.center.state('first')['manual_status'],'draft')
        self.assertEqual(self.center.state('first')['pending'],[])

    def test_locked_replay_is_a_comparison_only_and_checks_media(self):
        import threading
        from control_panel.session_store import SessionStore
        from control_panel.reprocess import compare_locked
        first=self.edit(self.run_sample(),'correct',start=12,contact=23,end=37,stroke='Forehand',valid=True)
        final=feedback(self.directory,dict(revision_id=first['revision_id'],case=2,reviewer='coach',
                   note='排除',action='correct',start=60,contact=66,end=72,evidence_frame=66,valid=False,stroke='Unknown'))
        def make_replay(name, video):
            p,_,_=self.make_source(name,video=video)
            dest=self.folder.parent/'reprocess'/name
            dest.parent.mkdir(exist_ok=True)
            p['session_dir'].rename(dest)
            return dest
        with self.assertRaisesRegex(ValueError,'视频'):
            compare_locked(self.directory,make_replay('bad','different'))
        replay=make_replay('retry','first')
        def provider(prompt,*args):
            return self.provider(next(p for p in PROMPTS.values() if prompt.startswith(p)), *args)
        result=compare_locked(self.directory,replay,send_frames=True,transport=provider)
        self.assertEqual(result['events'][0]['contact_frame'],23)
        self.assertEqual(snapshot(self.directory)['revision_id'],final['revision_id'])
        compare_locked(self.directory,replay,send_frames=True,transport=provider)
        self.assertEqual(self.steps[3:],['coaching','audit'])
        store=SessionStore(self.root,threading.RLock(),lambda:{})
        store.db.create_or_update_player('test','student')
        store.db.assign_session_player('first','student')
        timeline=store.growth('student')
        self.assertEqual(len(timeline['sessions']),1)
        self.assertEqual(timeline['sessions'][0]['count'],1)
        versions=store.growth('student','first')['versions']
        self.assertEqual([v['version_id'] for v in versions if v['active']],[final['revision_id']])
        newer,=[v for v in versions if v['kind']=='replay']
        self.assertEqual(newer['parent_id'],final['revision_id'])
        self.assertTrue(newer['swings'][0]['ratings'])
        self.assertFalse(newer['swings'][1]['included'])

    def test_replay_baseline_uses_new_geometry_and_new_scores_as_a_pair(self):
        from astra_review import reassess
        from camera_geometry import geometry_sha256
        from control_panel.reprocess import compare_locked
        def provider(prompt,*args):
            return self.provider(next(p for p in PROMPTS.values() if prompt.startswith(p)),*args)
        def full_source(name,video):
            paths,_,manifest=self.make_source(name,video=video)
            record=json.loads(manifest.read_text())
            doc=json.loads(paths['events'].read_text())
            geom=dict(status='resolved',stream_id='court1',roi=dict(points_px=[[1,2]]))
            geom['sha256']=geometry_sha256(geom)
            doc['session']['camera_geometry']=record['session']['camera_geometry']=geom
            paths['events'].write_text(json.dumps(doc))
            for artifact in record['artifacts']:
                if artifact['role']=='event_snapshot':
                    artifact['sha256']=digest(paths['events'])
            manifest.write_text(json.dumps(record))
            return paths['session_dir']
        first=self.edit(self.run_sample(),'correct',start=12,contact=23,end=37,stroke='Forehand',valid=True)
        both=feedback(self.directory,dict(revision_id=first['revision_id'],case=2,reviewer='coach',
            note='排除',action='correct',start=60,contact=66,end=72,evidence_frame=66,valid=False,stroke='Unknown'))
        source=reassess(self.directory,both['revision_id'],transport=provider)
        replay=self.folder.parent/'reprocess'/'new'
        replay.parent.mkdir()
        full_source('new','first').rename(replay)
        self.rating=4
        new=compare_locked(self.directory,replay,send_frames=True,transport=provider)
        self.rating=5
        self.run_sample(full_source('second','next'))
        option=self.center.state('first')['items'][0]['replay_option']
        self.assertEqual(option['revision_id'],new['revision_id'])
        params=dict(case=1,conditions='same',revision_id=source['revision_id'])
        with self.assertRaisesRegex(ValueError,'重跑基线'):
            train(self.directory,dict(params,baseline_replay='stale'),self.session)
        plan=train(self.directory,dict(params,baseline_replay=new['revision_id']),self.session)
        compared=train(self.directory,dict(case=1,revision_id=plan['revision_id'],same_conditions=True,
            practice_note='done'),self.session,self.target)
        task=compared['items'][0]['training']
        self.assertEqual(task['baseline_geometry'],new['geometry'])
        self.assertEqual((task['baseline'][0]['rating'],task['results'][0]['delta']),(4,1))
        self.assertFalse(self.center.state('first')['items'][0]['training']['stale'])
