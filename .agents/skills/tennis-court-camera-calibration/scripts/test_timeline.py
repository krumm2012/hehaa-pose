"""Exercise time boundaries without any real camera, event log or service."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import timeline as t


def at(hhmmss):
    return '2026-12-15T'+hhmmss+'+08:00'


class TimelineTests(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=patch.object(t,'ROOT',Path(temp.name))
        root.start()
        self.addCleanup(root.stop)
        self.cam='sim-camera'
        self.old=self.version(1)
        self.new=self.version(2)
        self.begin=dict(kind='confirm',at=at('08:00:00'),version=self.old,stream=self.cam)
        self.hit=dict(kind='impact',at=at('10:00:00'),until=at('10:05:00'),stream=self.cam)
        self.next=dict(kind='confirm',at=at('10:30:00'),until=at('11:00:00'),version=self.new,stream=self.cam)

    def version(self,x):
        g=dict(schema=t.SCHEMA,status='resolved',frame_size=[1280,720],stream_id=self.cam,roi={'x':x})
        return t.store_version(dict(g,sha256=t.geometry_sha256(g)),self.cam)['version']

    def check_span(self,lo,hi,**extra):
        for event in (self.next,self.begin,self.hit):
            t.log(event)
        events=t.changes(t.records(),self.cam)
        row=dict(start=at(lo),end=at(hi),stream=self.cam,size=[1280,720])
        return t.resolve(dict(row,**extra),events)

    def test_impact_never_resumes_by_itself(self):
        self.assertEqual(self.check_span('09:59:00','10:00:00')['candidate'],self.old)
        self.assertEqual(self.check_span('09:59:59','10:00:01')['status'],'crosses_change')
        for lo in ('10:00:00','10:05:00','10:20:00'):
            self.assertEqual(self.check_span(lo,'10:30:00')['status'],'after_impact')
        self.assertEqual(self.check_span('10:30:00','11:00:00')['candidate'],self.new)
        self.assertEqual(self.check_span('10:59:59','11:00:01')['status'],'crosses_change')
        self.assertEqual(self.check_span('11:00:00','11:00:01')['status'],'no_period')

    def test_conflicts_and_missing_evidence(self):
        self.assertEqual(self.check_span('10:31:00','10:31:01',applied=self.old)['status'],'history_conflict')
        self.assertEqual(self.check_span('10:31:00','10:31:01',size=[1920,1080])['status'],'size_mismatch')
        self.assertNotIn('candidate',self.check_span('10:31:00','10:31:01',issue='unreliable_pts'))
        with self.assertRaises(ValueError):
            t.changes([self.hit,dict(self.next,at=at('10:04:00'))],self.cam)
        with self.assertRaises(ValueError):
            t.lookup(self.old,'different-camera')

    def test_confirm_retry_and_void(self):
        def call(*argv):
            with patch.object(t.sys,'argv',['timeline','--store',str(t.ROOT),'--stream',self.cam,*argv]):
                return t.main()
        cmd=['confirm','--at',at('08:00:00'),'--version',self.old,'--evidence','reference still']
        event=call(*cmd)
        self.assertEqual(call(*cmd),event)
        self.assertEqual(len(t.records()),1)
        self.assertNotIn('effective_until',t.records()[0])
        call('void','--target',event['id'],'--evidence','incorrect timestamp')
        self.assertEqual(call('show')['changes'],[])
        with self.assertRaises(ValueError):
            call(*cmd)

    def test_clock_and_immutable_snapshots(self):
        self.assertEqual(t.timestamp('2026-12-15T02:00:00Z'),t.timestamp(at('10:00:00')))
        with self.assertRaises(ValueError):
            t.timestamp('2026-12-15T10:00:00')
        self.assertEqual(t.log(self.hit),t.log(self.hit))
        self.assertEqual(len(t.records()),1)
        file=t.ROOT/'versions'/(self.old+'.json')
        file.write_text(file.read_text().replace('1280','1281'))
        with self.assertRaises(ValueError):
            t.lookup(self.old,self.cam)


if __name__=='__main__':
    main()
