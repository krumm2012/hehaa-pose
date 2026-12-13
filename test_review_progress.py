import hashlib
import sqlite3
import threading
from contextlib import closing
from unittest import TestCase
from unittest.mock import patch

import astra_transport
import test_astra_review
from control_panel.astra import ReviewCenter
from control_panel.session_store import SessionStore
from control_panel.review_progress import ResumableTransport
from astra_protocol import ask


class InterruptedReviewTests(TestCase):
    def setUp(self):
        fixture = self.fixture = test_astra_review.AstraReviewTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        store = SessionStore(fixture.root, threading.RLock(), lambda:{})
        fixture.controller._session_store = store
        self.db = store.db
        self.review = self.center()
        self.calls = 0
        self.fail_at = 2

    def center(self):
        center = ReviewCenter(self.fixture.controller)
        self.addCleanup(center.pool.shutdown)
        return center

    def provider(self,*args):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('synthetic failure')
        value, meta = self.fixture.provider(*args)
        meta['request_sha256'] = hashlib.sha256(astra_transport.request_body(*args)).hexdigest()
        return value, meta

    def test_retry_after_restart_reuses_validated_rounds_and_never_sends_automatically(self):
        with patch('astra_transport.responses',side_effect=self.provider),patch('control_panel.astra.configured',return_value=True):
            self.review._run('first')
            self.assertEqual(self.calls,2)
            self.assertEqual(self.review.jobs['first']['saved'],1)
            with self.db._lock,closing(self.db._connect()) as conn:
                text=conn.execute('SELECT response FROM astra_rounds').fetchone()[0]
                self.assertNotIn('jpeg',text)
                self.assertNotIn('synthetic failure',text)
            next_center = self.center()
            self.assertEqual(next_center.state('first')['job']['status'],'interrupted')
            self.assertIn('coaching',next_center.state('first')['job']['stage'])
            req=dict(session_id='first',operation='start',send_frames=True)
            with self.assertRaisesRegex(ValueError,'确认'):
                next_center.request(req)
            self.assertEqual(self.calls,2)
            next_center.request(dict(req,confirm_retry=True))
            next_center.pool.shutdown()
            state=next_center.state('first')
            self.assertEqual(state['job']['status'],'completed',state['job'])
            self.assertEqual(len(state['calls']),3)
            self.assertEqual(self.calls,4)
            self.assertTrue(state['calls'][0]['resumed'])
            self.assertFalse(self.center().jobs)
            with self.db._lock,closing(self.db._connect()) as conn:
                self.assertEqual(conn.execute('SELECT count(*) FROM astra_rounds').fetchone()[0],0)

    def test_storage_failure_before_sending_never_leaves_a_running_job(self):
        with patch('astra_transport.responses') as network, patch('control_panel.astra.configured', return_value=True), \
                patch.object(self.review.progress, 'update', side_effect=sqlite3.OperationalError('disk error')):
            with self.assertRaisesRegex(ValueError, '未发送'):
                self.review.start('first')
            self.assertNotIn('first', self.review.jobs)
            self.review.jobs['first'] = dict(status='queued', stage='排队中', revision=None)
            self.review._run('first')
            self.assertEqual(self.review.jobs['first']['status'], 'failed')
            self.assertIn('本机存储', self.review.jobs['first']['stage'])
            network.assert_not_called()
            self.fixture.controller._notify_change.assert_called_once()

    def test_request_identity_and_rejected_response_are_not_reused(self):
        self.review.progress.update('first',None,'running','1/1 audit')
        transport=ResumableTransport(self.db,'first')
        def provider(*args):
            self.calls+=1
            value={'reviews':[dict(case=1,calibration='support',coaching='support',
                                   evidence=[99 if self.calls==1 else 2],reason='证据')]}
            return value,dict(request_sha256=hashlib.sha256(astra_transport.request_body(*args)).hexdigest())
        def run(image):
            return ask('audit',[dict(case=1,frames=[2])],[('frame',image)],transport)
        with patch('astra_transport.responses',side_effect=provider):
            with self.assertRaises(ValueError):
                run('x')
            self.assertFalse(run('x')[1].get('resumed'))
            self.assertTrue(run('x')[1]['resumed'])
            self.assertFalse(run('y')[1].get('resumed'))
            self.review.progress.update('first','revision','queued','排队中')
            self.assertFalse(run('x')[1].get('resumed'))
            self.assertEqual(self.calls,4)
