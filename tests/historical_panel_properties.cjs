const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const editor = readFileSync(path.join(root, "static/js/roi_editor.js"), "utf8");
const groundPage = readFileSync(path.join(root, "ground_calibration.html"), "utf8");

function roiPage(stream, imageSize) {
  const elements = new Map();
  const windowListeners = new Map();
  const canvasListeners = new Map();
  const drawn = [];
  const requests = [];
  const $ = id => {
    if (!elements.has(id)) elements.set(id, { style: {}, addEventListener() {} });
    return elements.get(id);
  };
  const image = $("preview-image");
  Object.assign(image, {
    naturalWidth: imageSize[0],
    naturalHeight: imageSize[1],
    clientWidth: imageSize[0],
    clientHeight: imageSize[1],
    getBoundingClientRect: () => ({ left: 25, top: 53 }),
  });
  $("preview-stage-container").getBoundingClientRect = () => ({ left: 20, top: 48 });
  const canvas = $("roi-canvas");
  const brush = new Proxy({
    clearRect: () => { drawn.length = 0; },
    fillText: text => drawn.push(text),
    measureText: text => ({ width: text.length * 5 }),
  }, { get: (target, key) => target[key] ?? (() => {}) });
  Object.assign(canvas, {
    width: 300,
    height: 150,
    getContext: () => brush,
    getBoundingClientRect: () => ({
      left: 20 + parseFloat(canvas.style.left),
      top: 48 + parseFloat(canvas.style.top),
      width: parseFloat(canvas.style.width),
      height: parseFloat(canvas.style.height),
    }),
    addEventListener: (type, fn) => canvasListeners.set(type, fn),
  });
  $("roi_mirror_exclusion").checked = true;
  const context = vm.createContext({
    $, selectedStream: () => stream, document: { querySelectorAll: () => [] },
    window: { addEventListener: (type, fn) => windowListeners.set(type, fn) },
    refreshPreview: async () => true, savePreset() {}, showToast() {}, updateStreamMeta() {},
    api: async (url, request) => {
      const data = JSON.parse(request.body);
      requests.push({ url, data });
      return { json: async () => ({ success: true, points: data.points }) };
    },
  });
  vm.runInContext(editor, context);
  return {
    canvas, image, drawn, requests,
    run: source => vm.runInContext(source, context),
    resize(width, height) {
      Object.assign(image, { clientWidth: width, clientHeight: height });
      windowListeners.get("resize")();
    },
    move(sourcePoint, type) {
      const { left, top, width, height } = canvas.getBoundingClientRect();
      const event = {
        clientX: left + sourcePoint[0] * width / canvas.width,
        clientY: top + sourcePoint[1] * height / canvas.height,
      };
      (type === "mousedown" ? canvasListeners : windowListeners).get(type)(event);
    },
  };
}

function scaled(points, size) {
  return points.map(point => point.map((value, axis) => Math.round(value * size[axis])));
}

test("corner labels and saved ROI follow the selected source through letterboxing and redraw", async () => {
  const court = [[.13, .25], [.74, .27], [.88, .81], [.10, .83]];
  const mirror = [[.29, .09], [.63, .08], [.62, .37], [.28, .38]];
  const order = [2, 0, 3, 1];
  for (const size of [[640, 480], [2560, 1440], [1080, 1920]]) {
    for (const target of ["court", "mirror"]) {
      const courtPixels = scaled(court, size);
      const mirrorPixels = scaled(mirror, size);
      const stream = {
        stream_id: "court-02", frame_size: size,
        points: order.map(i => courtPixels[i]),
        mirror_view: { polygon: order.map(i => mirror[i]) },
      };
      const page = roiPage(stream, size.map(v => v / 2));
      await page.run("toggleRoiEditor(true)");
      page.run(`setEditTarget("${target}")`);
      const base = target === "court" ? courtPixels : mirrorPixels;
      const prefix = target === "court" ? "P" : "M";
      const corners = ["左上", "右上", "右下", "左下"];
      for (const box of [[350, 125], [115, 410]]) {
        page.resize(...box);
        assert.equal(page.canvas.width, size[0]);
        assert.equal(page.canvas.height, size[1]);
        const before = base[0];
        const after = before.map(v => v + 4);
        page.move(before, "mousedown");
        page.move(after, "mousemove");
        page.move(after, "mouseup");
        base[0] = after;
        for (const [i, point] of base.entries()) {
          assert.ok(page.drawn.includes(`${prefix}${i + 1} (${corners[i]}) [${point.join(", ")}]`));
        }
      }
      await page.run("saveRoiBoundary()");
      const posted = page.requests[0];
      assert.equal(posted.url, "/api/roi/config");
      assert.equal(posted.data.stream_id, "court-02");
      assert.deepEqual(posted.data.points, courtPixels);
      assert.deepEqual(posted.data.mirror_polygon, mirrorPixels.map(point =>
        point.map((v, axis) => Number((v / size[axis]).toFixed(4)))));
      assert.equal(posted.data.mirror_exclusion, true);
    }
  }
});

test("resize preserves edits when another ROI is missing or being redrawn", async () => {
  const size = [800, 600];
  const court = [[105, 190], [660, 191], [730, 490], [89, 498]];
  const mirror = [[.22, .18], [.70, .21], [.73, .41], [.20, .42]];
  for (const empty of ["court", "mirror"]) {
    for (const redrawing of [false, true]) {
      const stream = { stream_id: "court-02", frame_size: size };
      stream.points = redrawing || empty !== "court" ? court : [];
      stream.mirror_view = { polygon: redrawing || empty !== "mirror" ? mirror : [] };
      const page = roiPage(stream, [400, 300]);
      await page.run("toggleRoiEditor(true)");
      const active = redrawing ? empty : (empty === "court" ? "mirror" : "court");
      const prefix = active === "court" ? "P" : "M";
      page.run(`setEditTarget("${active}")`);
      if (redrawing) {
        page.run("startRepointRoi()");
      } else {
        const before = active === "court" ? court[0] : scaled(mirror, size)[0];
        const after = before.map(v => v + 10);
        page.move(before, "mousedown");
        page.move(after, "mousemove");
        page.move(after, "mouseup");
      }
      const visibleCorners = () => page.drawn.filter(text => text.startsWith(prefix));
      const edited = visibleCorners();
      assert.equal(edited.length, redrawing ? 0 : 4);
      for (const box of [[300, 460], [720, 330]]) {
        page.resize(...box);
        assert.deepEqual(visibleCorners(), edited, `${active}, redraw=${redrawing}`);
      }
    }
  }
});

test("ground export keeps source identity, corners, and affirmative flags in supported drafts", async () => {
  const start = groundPage.indexOf("function exportDocument(");
  const end = groundPage.indexOf("function inputChanged(", start);
  const handler = groundPage.split("\n").find(line => line.startsWith("$('export').onclick="));
  for (const size of [[640, 480], [1440, 1080]]) {
    const corners = [[.1, .2], [.7, .2], [.8, .8], [.1, .8]];
    const draft = { front: scaled(corners, size), back: scaled([...corners].reverse(), size) };
    const binding = { kind: "video_sha256", stream_id: `court-${size[0]}`, source_id: "a".repeat(64) };
    for (const mask of [0, 1, 2, 3, 4, 5, 6, 7]) {
      const elements = {
        width: { value: "3.35" }, length: { value: "5.25" }, measured: { checked: Boolean(mask & 1) },
        geometry: { checked: Boolean(mask & 2) }, paired: { checked: Boolean(mask & 4) },
        checks: { value: "[]" }, export: {}, result: {},
      };
      const downloads = [];
      let blob;
      const context = vm.createContext({
        $: id => elements[id], draft, context: { binding, image_size: size }, origin: { kind: "manual_points" },
        Blob, structuredClone, document: { createElement: tag => {
          assert.equal(tag, "a");
          return { click() { downloads.push({ name: this.download, url: this.href }); } };
        } },
        URL: {
          createObjectURL: value => { blob = value; return "blob:calibration"; },
          revokeObjectURL: value => { assert.equal(value, "blob:calibration"); },
        }, setTimeout: fn => fn(),
      });
      vm.runInContext(groundPage.slice(start, end) + "\n" + handler, context);
      elements.export.onclick();
      assert.deepEqual(downloads, [{ name: "analyzer_ground_calibration.json", url: "blob:calibration" }],
        elements.result.textContent);
      assert.equal(blob.type, "application/json");
      const exported = JSON.parse(await blob.text());
      assert.deepEqual(exported.binding, binding);
      assert.deepEqual(exported.image_size, size);
      assert.deepEqual(exported.views.front.points, draft.front);
      assert.deepEqual(exported.views.back.points, draft.back);
      assert.equal(exported.dimensions_measured, Boolean(mask & 1));
      assert.equal(exported.camera_geometry_confirmed, Boolean(mask & 2));
      assert.equal(exported.correspondence_confirmed, Boolean(mask & 4));
      elements.width.value = "0";
      elements.export.onclick();
      assert.equal(downloads.length, 1);
    }
  }
});
