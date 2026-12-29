const assert = require("node:assert/strict");
const {test} = require("node:test");
const preview = require("../static/js/live_3d.js");

test("live preview accepts only a current frame of this run", () => {
  const packet = {schema:"tennis.live-3d.v1",session_id:"run",frame_id:13,state:"live",
                  captured_at_ms:1000,max_age_ms:750};
  assert.ok(preview.accept(packet, "run", 12, 1040));
  assert.ok(!preview.accept(packet, "old", 12, 1040));
  assert.ok(!preview.accept(packet, "run", 14, 1040));
  assert.ok(!preview.accept(packet, "run", 12, 1751));
  assert.ok(!preview.accept(packet, "run", 12, 999));
  assert.ok(!preview.accept({...packet,state:"inactive"}, "run", 12, 1040));
});

test("a hidden elbow never reads as a complete arm", () => {
  const frame = {joints:{right_shoulder:[1,2,3],right_wrist:[1,2,3]},
                 rejections:{right_elbow:"arm_jump"}};
  assert.match(preview.arm(frame, "right"), /肘隐藏.*跳变/);
  frame.joints.right_elbow = [1,2,3];
  assert.match(preview.arm(frame, "right"), /可见/);
  frame.reason = "mirror_jump";
  assert.equal(preview.arm(frame, "right"), "—");
});

test("estimated stream time is never displayed as media PTS", () => {
  assert.match(preview.clock({basis:"media_pts",quality:"reported",timestamp_seconds:5.7825}), /源 PTS/);
  assert.match(preview.clock({basis:"nominal_fps",quality:"estimated",timestamp_seconds:5.78}), /估时/);
  assert.match(preview.clock({basis:"media_pts",quality:"duplicate",timestamp_seconds:5.78}), /仅同帧/);
  assert.match(preview.clock(null), /仅同帧/);
});
