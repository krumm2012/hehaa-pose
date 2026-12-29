"""Exercise the actual event-card JavaScript with a minimal DOM in Node."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node is required for frontend regression')
class ControlPanelKinematicDisplayTests(unittest.TestCase):
    def render(self, sequence):
        return self.render_event({'event_id': 3, 'extended_biomechanics': {'kinematic_sequence': sequence}})

    def render_event(self, event):
        static_feed = Path(__file__).parent / 'static' / 'js' / 'swing_feed.js'
        page = static_feed.read_text(encoding='utf-8') if static_feed.exists() else Path(__file__).with_name('local_control_panel.html').read_text()
        harness = '''
const elements = {};
const makeEl = (id = '') => ({
  id, _html: '', dataset: {}, style: {}, children: [], parentNode: null,
  removeAttribute: () => {},
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter(c => c !== this);
      this.parentNode._sync();
    }
  },
  _sync() { this._html = this.children.map(c => c.outerHTML || c._html || '').join('\\n'); },
  insertBefore(node, ref) {
    node.parentNode = this;
    const idx = ref ? this.children.indexOf(ref) : -1;
    if (idx >= 0) this.children.splice(idx, 0, node); else this.children.push(node);
    this._sync();
  },
  replaceChild(newNode, oldNode) {
    newNode.parentNode = this;
    const idx = this.children.indexOf(oldNode);
    if (idx >= 0) this.children[idx] = newNode; else this.children.push(newNode);
    this._sync();
  },
  appendChild(node) { this.insertBefore(node, null); },
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; },
});
const $ = id => elements[id] || (elements[id] = makeEl(id));
const document = {
  getElementById: id => elements[id] || null,
  createElement: tag => tag === 'template'
    ? {
        _html: '',
        set innerHTML(v) { this._html = v; },
        get content() {
          const child = makeEl();
          child.outerHTML = this._html;
          child.id = (this._html.match(/id="([^"]+)"/) || [])[1] || '';
          return { firstElementChild: child };
        },
      }
    : makeEl(),
};
filterOnlyValidSwings = false;
const escapeHtml = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
'''
        result = subprocess.run(['node', '-e', page + harness + '\nrenderSwingsFeed(' + json.dumps([event]) + ");process.stdout.write(elements['swings-feed-list'].innerHTML);"],
                                capture_output=True, text=True, check=True)
        return result.stdout

    def test_unresolved_zero_interval_is_neutral_and_explained(self):
        page = self.render({'sequence_quality': 'UNRESOLVED_AT_FRAME_RATE',
                            'latency_hip_to_shoulder_ms': 0, 'latency_shoulder_to_racket_ms': 0,
                            'coach_eligible': False, 'confidence': 0,
                            'sampling_interval_ms': 41, 'peak_time_uncertainty_ms': 82,
                            'cross_validation': {'status': 'single_view'}})
        self.assertNotIn('UNRESOLVED_AT_FRAME_RATE', page)
        self.assertNotIn('badge-seq disconnected', page)
        self.assertIn('先后难以分辨', page)
        self.assertIn('髋—肩', page)
        self.assertIn('肩—拍', page)

    def test_missing_peaks_are_not_shown_as_zero(self):
        page = self.render({'sequence_quality': None, 'latency_hip_to_shoulder_ms': None,
                            'latency_shoulder_to_racket_ms': None,
                            'cross_validation': {'status': 'unavailable'}})
        self.assertIn('证据不足', page)
        self.assertIn('暂无可用峰值间隔', page)
        self.assertNotIn('0.0 ms', page)
        self.assertNotIn('badge-seq disconnected', page)

    def test_unvalidated_order_never_gets_a_technical_fault_badge(self):
        page = self.render({'sequence_quality': 'DISCONNECTED', 'coach_eligible': False,
                            'confidence': 0, 'latency_hip_to_shoulder_ms': -40,
                            'cross_validation': {'status': 'single_view'}})
        self.assertIn('单视角参考 · 未验证', page)
        self.assertIn('髋—肩 -40.0 ms', page)
        self.assertNotIn('badge-seq disconnected', page)

    def test_candidate_racket_peak_is_shown_as_diagnostic_reference(self):
        page = self.render({'sequence_quality': 'UNRESOLVED_AT_FRAME_RATE',
                            'latency_hip_to_shoulder_ms': 0,
                            'racket_peak_frame': None,
                            'racket_candidate_peak_frame': 25,
                            'racket_candidate_peak_speed': 2304.2,
                            'candidate_latency_shoulder_to_racket_ms': 278.4,
                            'coach_eligible': False, 'confidence': 0,
                            'sampling_interval_ms': 40, 'peak_time_uncertainty_ms': 80,
                            'cross_validation': {'status': 'single_view'}})
        self.assertIn('含候选拍峰', page)
        self.assertIn('肩—拍(候选F25) +278.4 ms @ 2304px/s', page)
    def test_cadence_sensitive_shows_candidates_and_amber_badge(self):
        page = self.render({'sequence_quality': None,
                            'latency_hip_to_shoulder_ms': None,
                            'candidate_hip_peak_frame': 103,
                            'candidate_shoulder_peak_frame': 103,
                            'candidate_latency_hip_to_shoulder_ms': 0.0,
                            'racket_peak_frame': None,
                            'racket_candidate_peak_frame': 102,
                            'racket_candidate_peak_speed': 3180.5,
                            'candidate_latency_shoulder_to_racket_ms': -14.8,
                            'coach_eligible': False, 'confidence': 0,
                            'sampling_interval_ms': 41.3, 'peak_time_uncertainty_ms': 82.7,
                            'cross_validation': {'status': 'unavailable', 'reason': 'cadence_sensitive_peak'}})
        self.assertIn('短时间间隔敏感 · 暂停判定', page)
        self.assertIn('badge-seq cadence_sensitive', page)
        self.assertIn('髋—肩(候选F103) 0.0 ms', page)
        self.assertIn('肩—拍(候选F102) -14.8 ms @ 3181px/s', page)

    def test_cadence_regularized_reference_shows_nominal_fps_reference(self):
        page = self.render({'sequence_quality': None,
                            'latency_hip_to_shoulder_ms': None,
                            'cross_validation': {'status': 'unavailable', 'reason': 'cadence_sensitive_peak'},
                            'cadence_regularized_reference': {
                                'cross_validation_status': 'single_view',
                                'hip_peak_frame': 98,
                                'shoulder_peak_frame': 100,
                                'racket_peak_frame': 102,
                                'latency_hip_to_shoulder_ms': 80.0,
                                'latency_shoulder_to_racket_ms': 80.0,
                            }})
        self.assertIn('等帧率参考 · 已抑制PTS抖动', page)
        self.assertIn('badge-seq cadence_sensitive', page)
        self.assertIn('髋—肩(等帧率) +80.0 ms', page)
        self.assertIn('肩—拍(等帧率) +80.0 ms', page)

    def test_frozen_seven_point_projection(self):
        audit = dict(model="fixed_pitch_seven_point_v1", camera_height_m=3.3, camera_pitch_deg=23.29,
                     eligible=True, tolerance_px=10., max_reprojection_px=7.09277)
        speed = dict(geometry_audit=audit, ground_calibration_state="eligible", max_kmh=27.7,
                     status="homography_height_debiased", ground_calibration_sha256="a"*64)
        row = dict(event_id=1, extended_biomechanics=dict(racket_head_speed=speed, kinematic_sequence={}))
        page = self.render_event(row)
        for label in ("3.30 m", "23.29°", "7.09 px", "门限 10 px", "27.7 km/h", "未独立验证"):
            self.assertIn(label, page)
        audit['eligible'] = False
        speed['ground_calibration_state'] = 'projection_model_inconsistent'
        page = self.render_event(row)
        self.assertNotIn('27.7 km/h', page)
        self.assertIn('七点重投影误差超过门限', page)

    def test_speed_card_three_tier_display(self):
        win_page = self.render_event({'event_id': 4, 'extended_biomechanics': {
            'racket_head_speed': {'contact_px_s': None, 'contact_window_px_s': 4200, 'max_px_s': 6500},
            'kinematic_sequence': {},
        }})
        self.assertIn('4200', win_page)
        self.assertIn('触球窗口峰值', win_page)
        self.assertIn('事件峰值 6500 px/s', win_page)

        max_page = self.render_event({'event_id': 5, 'extended_biomechanics': {
            'racket_head_speed': {'contact_px_s': None, 'contact_window_px_s': None, 'max_px_s': 6500},
            'kinematic_sequence': {},
        }})
        self.assertIn('6500', max_page)
        self.assertIn('事件峰值（触球窗口无有效速度 · km/h 未标定）', max_page)

    def test_contact_and_peak_identify_their_own_measurement_point(self):
        page = self.render_event({'event_id': 6, 'extended_biomechanics': {
            'racket_head_speed': {'contact_px_s': 0, 'measurement_point': 'sweet_spot_7pt',
                                  'max_px_s': 4400, 'max_measurement_point': 'raw_racket_box_center'},
            'kinematic_sequence': {},
        }})
        self.assertIn('候选触球帧 · 甜点', page)
        self.assertIn('事件峰值 4400 px/s · 拍框中心', page)
        self.assertNotIn('球拍框中心像素速度', page)

    def test_frozen_estimate_is_separate_from_image_peak_and_missing_contact(self):
        from report_rendering import _racket_speed_display

        speed = dict(max_px_s=2340.94, max_frame_id=152, max_measurement_point='sweet_spot_7pt',
                     max_kmh=41.3, max_kmh_frame_id=183, max_kmh_measurement_point='head_top_7pt',
                     contact_px_s=None, contact_kmh=None, status='homography_height_debiased',
                     ground_calibration_sha256='b'*64, ground_calibration_state='eligible',
                     max_kmh_geometry_assumptions=dict(height_source='assumed_same_height',
                                                       camera_height_m=3.1, racket_height_m=1.2))

        def render(ground=None, **updates):
            data = dict(speed, **updates)
            return (self.render_event({'event_id': 2, 'ground_reference': ground,
                                       'extended_biomechanics': {'racket_head_speed': data}}),
                    _racket_speed_display(data, ground)[1])

        for page in render():
            for text in ('2341', 'F152', '甜点', '触球窗口无有效速度', '事件峰值', '约 41.3 km/h',
                         '拍头顶点', 'F183', '3.1 m', '1.2 m', '未独立验证'):
                self.assertIn(text, page)
            self.assertNotIn('km/h 未标定', page)
            self.assertNotIn('候选触球帧约', page)
        for page in render(max_kmh=None, status='no_valid_speed'):
            self.assertIn('已载入地面标定', page)
            self.assertNotIn('未标定', page)
        for page in render(ground_calibration_sha256=None, status='uncalibrated', ground_calibration_state=None):
            self.assertIn('本场分析未使用地面标定', page)
            self.assertNotIn('41.3 km/h', page)
        for page in render(max_kmh_at_limit=True):
            self.assertIn('达到模型上限', page)
            self.assertNotIn('41.3 km/h', page)
        for page in render(contact_px_s=0, contact_kmh=0):
            self.assertIn('约 0.0 km/h', page)
            self.assertNotIn('触球窗口无有效速度', page)
        for page in render(ground={'rejected_reasons': {'camera_geometry_not_confirmed': 20}}):
            self.assertNotIn('41.3 km/h', page)
            self.assertIn('2341', page)
        for page in render(contact_time_basis='racket_identity_changed'):
            self.assertIn('球拍或测量点不一致', page)
        for page in render(ground_calibration_state='projection_model_inconsistent',
                           fixed_measurement_point='sweet_spot_7pt', interval_count=47, sample_count=3,
                           outside_footprint_count=0, outside_ground_image_count=3,
                           time_exclusions={'source_interval_short': 2}):
            self.assertIn('固定甜点 · 有效 3/47 段', page)
            self.assertIn('时间异常 2 段', page)
            self.assertIn('四角与假设相机模型不符', page)
            self.assertNotIn('超出该高度', page)
            self.assertNotIn('41.3 km/h', page)
        for page in render(ground_calibration_state='projection_model_inconsistent',
                           fixed_measurement_point='sweet_spot_7pt', interval_count=47, sample_count=33,
                           input_region_policy='offline_front_sweet_spot_v1', region_edge_frames=[155, 168]):
            self.assertIn('正面裁切 · 固定甜点 · 有效 33/47 段', page)
            self.assertIn('候选框触及裁切边缘 · 请核对 F155、F168', page)
            self.assertNotIn('41.3 km/h', page)
        for page in render(ground_calibration_state='outside_calibrated_footprint'):
            self.assertIn('超出该高度对应的标定范围', page)
            self.assertNotIn('41.3 km/h', page)


if __name__ == '__main__':
    unittest.main()
