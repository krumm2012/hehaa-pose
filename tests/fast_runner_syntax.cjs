const { spawnSync } = require("node:child_process");
const { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } = require("node:fs");
const { tmpdir } = require("node:os");
const { join } = require("node:path");
const assert = require("node:assert/strict");
const { test } = require("node:test");

test("the fast checks reject a syntax error at every frontend script position", () => {
  const root = mkdtempSync(join(tmpdir(), "tennis-fast-tests-"));
  const directory = join(root, "static/js");
  const filenames = ["a.js", "b.js", "swing_feed.js"];
  try {
    mkdirSync(directory, { recursive: true });
    mkdirSync(join(root, "tests"));
    mkdirSync(join(root, "scripts"));
    const runner = join(root, "scripts/run_fast_tests.sh");
    copyFileSync(join(__dirname, "../scripts/run_fast_tests.sh"), runner);
    writeFileSync(join(root, "tests/smoke.cjs"), 'require("node:test")("fixture", () => {});');

    for (const invalidFile of [...filenames, null]) {
      for (const name of filenames) {
        writeFileSync(join(directory, name), name === invalidFile ? "const invalid = ;" : "void 0;");
      }
      const result = spawnSync("bash", [runner], {
        encoding: "utf8",
        env: { ...process.env, PYTHON_BIN: "/usr/bin/true" },
      });
      assert.ifError(result.error);
      if (invalidFile) {
        assert.notEqual(result.status, 0, invalidFile);
        assert.ok(result.stderr.includes(invalidFile), result.stderr);
        assert.ok(!result.stdout.includes("[2/3]"), result.stdout);
      } else {
        assert.equal(result.status, 0, result.stderr);
      }
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
