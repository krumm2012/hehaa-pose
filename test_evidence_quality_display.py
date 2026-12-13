"""Exercise real report renderers at the misleading-percent presentation seam."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from realtime_swing_pipeline import RealtimeSwingOutputManager
from swing_report_builder import render_report_html


def event():
    return {'event_id':1,'stroke_type':'Forehand','confidence':.93,
        'start_frame':0,'contact_frame':2,'peak_frame':2,'end_frame':4,
        'coach_advices':[{'message':'请复核','category':'review','confidence':0}],
        'biomechanics':{'metrics':{'arm_extension':{'value':130,'unit':'deg_2d',
            'confidence':.92,'coach_eligible':True}},'extended_biomechanics':{}}}


def live_html(sample=None):
    with TemporaryDirectory() as tmp:
        manager=RealtimeSwingOutputManager(str(Path(tmp)/'events.json'),str(Path(tmp)/'report.html'),
            str(Path(tmp)/'clips'),25,(100,100),5)
        try:return manager._render_live_html({'summary':{},'events':[sample or event()]})
        finally:manager.close()


class EvidenceQualityDisplayTests(unittest.TestCase):
    def test_distinct_window_and_peak_points_in_both_reports(self):
        sample = event()
        speed = {'contact_window_px_s': 2300, 'measurement_point': 'head_top_7pt',
                 'max_px_s': 4800, 'max_measurement_point': 'raw_racket_box_center'}
        sample['racket_speed'] = speed
        sample['extended_biomechanics'] = {'racket_head_speed': speed}
        with TemporaryDirectory() as tmp:
            standalone = render_report_html({'paths': {}, 'events': [sample], 'summary': {}},
                                            str(Path(tmp) / 'report.html'))
        for report in (standalone, live_html(sample)):
            self.assertIn('触球窗口峰值 2300 px/s（拍头顶点）', report)
            self.assertIn('事件峰值 4800 px/s（拍框中心）', report)
            self.assertNotIn('球拍框中心像素速度', report)

    def test_unverified_fallback_never_borrows_contact_landmark(self):
        from report_rendering import _image_speed_text
        legacy = {'measurement_point': 'sweet_spot_7pt', 'contact_window_px_s': 400,
                  'max_px_s': 4800}
        self.assertNotIn('甜点', _image_speed_text(legacy))
        self.assertIn('0 px/s（甜点）', _image_speed_text(dict(legacy, contact_px_s=0)))

    def test_live_metric_percent_has_explicit_uncalibrated_meaning(self):
        report=live_html()
        self.assertTrue('证据参考 92%' in report,'missing explicit metric evidence label')
        self.assertTrue('未经准确率校准' in report,'missing calibration limitation')
        self.assertFalse('<small>92%</small>' in report,'bare percent remains')

    def test_review_prompt_does_not_show_a_zero_percent_rating(self):
        report=live_html()
        self.assertTrue('复核提示' in report,'missing review prompt status')
        self.assertFalse('<small>0%</small>' in report,'review prompt still looks like zero rating')

    def test_standalone_advice_percent_is_also_disclosed(self):
        e=event();e['advice_list']=[{'message':'核对画面','confidence':.82,'category':'capture'}]
        with TemporaryDirectory() as tmp:
            report=render_report_html({'paths':{},'events':[e],'summary':{}},str(Path(tmp)/'report.html'))
        self.assertTrue('证据参考 82%' in report,'missing standalone advice evidence label')
        self.assertTrue('未经准确率校准' in report,'missing standalone calibration limitation')


if __name__=='__main__':unittest.main()
