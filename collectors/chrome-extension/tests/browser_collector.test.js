const test = require("node:test");
const assert = require("node:assert/strict");
const {
  sanitizePath,
  isExcludedDomain,
  parseAndSanitizeUrl,
  buildBrowserEvent,
  ActiveTabStateMachine,
} = require("../tab_tracker.js");
const { enqueue, flushQueue } = require("../event_sender.js");

test("parseAndSanitizeUrl strips query strings, fragments, and redacts IDs", () => {
  const res = parseAndSanitizeUrl(
    "https://www.pytorch.org/docs/stable/123456789/index.html?token=supersecret#section2"
  );
  assert.equal(res.ignored, false);
  assert.equal(res.domain, "pytorch.org");
  assert.equal(res.url_path, "/docs/stable/<ID>/index.html");
  assert.ok(!res.url_path.includes("supersecret"));
  assert.ok(!res.url_path.includes("#"));

  assert.equal(
    sanitizePath("/chat/123e4567-e89b-12d3-a456-426614174000/view"),
    "/chat/<ID>/view"
  );
});

test("ignores internal protocols and enforces subdomain exclusion", () => {
  assert.equal(parseAndSanitizeUrl("chrome://extensions").ignored, true);
  assert.equal(parseAndSanitizeUrl("brave://settings").ignored, true);
  assert.equal(parseAndSanitizeUrl("file:///C:/secret.txt").ignored, true);
  assert.equal(isExcludedDomain("mail.google.com"), true);
  assert.equal(isExcludedDomain("sub.mail.google.com"), true);
  assert.equal(isExcludedDomain("docs.python.org"), false);
});

test("buildBrowserEvent blocks incognito and redacts excluded domains", () => {
  assert.equal(
    buildBrowserEvent({
      tabId: 1,
      url: "https://pytorch.org/docs/stable/",
      title: "Secret Tab",
      incognito: true,
    }),
    null
  );

  const ex = buildBrowserEvent({
    tabId: 2,
    url: "https://mail.google.com/mail/u/0/#inbox",
    title: "Private Bank Email",
  });
  assert.equal(ex.event_type, "excluded_domain");
  assert.equal(ex.domain, null);
  assert.equal(ex.page_title, "");
  assert.equal(ex.url_path, "");
});

test("ActiveTabStateMachine tracks focus transitions and prevents background inflation", () => {
  const sm = new ActiveTabStateMachine();
  const t1 = { tab_id: 1, domain: "github.com", url_path: "/org/repo" };
  const t2 = { tab_id: 2, domain: "pytorch.org", url_path: "/docs" };

  assert.equal(sm.activateTab(t1, 1000), null);
  const leave = sm.activateTab(t2, 11000);
  assert.equal(leave.domain, "github.com");
  assert.equal(leave.duration_seconds, 10);

  const blur = sm.setWindowFocus(false, 16000);
  assert.equal(blur.event_type, "window_blur");
  assert.equal(blur.duration_seconds, 5);

  // Switching tabs while unfocused MUST NOT count background time
  assert.equal(sm.activateTab(t1, 60000), null);
});

test("enqueue caps size and flushQueue retains unsent events on failure", async () => {
  let q = [];
  for (let i = 1; i <= 5; i++) q = enqueue(q, { id: i }, 3);
  assert.deepEqual(q.map((x) => x.id), [3, 4, 5]);

  let calls = 0;
  const mockFetch = async () => {
    calls += 1;
    if (calls === 2) throw new Error("network down");
    return { ok: true, json: async () => ({ status: "ok" }) };
  };
  const res = await flushQueue(q, "http://127.0.0.1:8001", "", mockFetch);
  assert.equal(res.flushed, 1);
  assert.deepEqual(res.remaining.map((x) => x.id), [4, 5]);
});
