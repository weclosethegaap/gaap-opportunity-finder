/* GAAP Opportunity Finder. Runs entirely in the browser: no server, no AI, no tracking.
 *
 * Students can type the way they talk ("free summer science stuff for a 14 year old"). The
 * query is read for age, grade, "free", "online" and opportunity type; those become filter
 * chips the student can remove. The remaining words are matched against each opportunity
 * (with common synonyms, e.g. "doctor" also finds "medicine").
 */
(function () {
  "use strict";

  // ---- text helpers ---------------------------------------------------------------------
  const STOP = new Set(("a an and are as at be but by can could do does for from get got had has have how i if in into " +
    "is it its me my of on or our so that the their them then there these they this to was we were what when where " +
    "which who whom why will with would you your any some just also than very im i'm am want looking look find need " +
    "like interested into stuff things thing something program programs opportunity opportunities please help good best " +
    "year years old girl girls teen teens student students high school live living lives located based from " +
    "go goes attend attending currently interested become").split(" "));

  // "Smart search": each everyday word also matches the niche terms programs actually use.
  // Plain data, so GAAP can extend it without touching the search code.
  const SYNONYMS = {
    // health and medicine
    doctor: ["medicine", "medical", "premed", "health", "biology", "hospital", "shadowing", "biomedical", "science", "research"],
    nurse: ["nursing", "health", "medical", "hospital", "science"], medicine: ["medical", "premed", "health", "biology", "biomedical", "science", "research"],
    medical: ["medicine", "health", "biomedical"], health: ["medicine", "medical", "public"], premed: ["medicine", "medical", "biology"],
    vet: ["veterinary", "animal", "biology"], psychology: ["neuroscience", "mental", "health"],
    // science and research
    science: ["stem", "research", "biology", "chemistry", "physics", "lab", "fair", "isef"],
    stem: ["science", "technology", "engineering", "math", "research"], research: ["science", "lab", "mentor", "fair", "isef"],
    lab: ["research", "laboratory", "science"], biology: ["life", "medicine", "genetics", "research"],
    chemistry: ["science", "research"], physics: ["science", "astronomy", "research"], space: ["astronomy", "nasa", "physics", "aerospace"],
    math: ["mathematics", "maths", "olympiad"], engineer: ["engineering", "robotics"], engineering: ["engineer", "stem", "robotics"],
    robot: ["robotics", "engineering"], experiment: ["research", "science", "fair"],
    // tech
    coding: ["computer", "computing", "programming", "software", "app", "hackathon", "tech", "code", "klossy"],
    code: ["coding", "computer", "computing", "programming"], programming: ["coding", "computer", "computing", "software"],
    cs: ["computer", "computing", "coding"], computer: ["computing", "coding", "technology", "tech"],
    tech: ["technology", "computer", "computing", "coding", "engineering"], technology: ["tech", "computer", "computing"],
    app: ["coding", "software", "computer"], ai: ["artificial", "intelligence", "machine", "data", "computing"],
    game: ["coding", "design", "computer"], cyber: ["cybersecurity", "computing", "security"],
    // money
    money: ["scholarship", "award", "prize", "stipend", "grant", "paid", "cash"], cash: ["prize", "award", "money"],
    paid: ["stipend", "salary", "paid", "wage"], free: ["free", "funded", "fee"], college: ["university", "scholarship"],
    // work and experience
    job: ["internship", "work", "paid"], work: ["internship", "job"], intern: ["internship"], experience: ["internship", "research", "program"],
    // writing, arts, humanities
    writing: ["writer", "essay", "journalism", "poetry", "creative", "literature"], writer: ["writing", "essay"],
    essay: ["writing", "essays"], poetry: ["writing", "poem", "poems"], journalism: ["writing", "media", "news"],
    art: ["arts", "design", "creative", "visual"], design: ["art", "arts", "creative"], music: ["arts", "musician"],
    film: ["video", "media"], history: ["humanities", "social"], philosophy: ["humanities", "essay"],
    humanities: ["history", "literature", "philosophy", "social"],
    // civics and leadership
    law: ["policy", "government", "legal", "civics"], politics: ["policy", "government", "civics"],
    policy: ["government", "law", "civics"], government: ["policy", "civics", "congressional"],
    leadership: ["leader", "leaders", "fellowship", "service", "civic"], volunteer: ["service", "community", "nonprofit"],
    activism: ["service", "advocacy", "community", "civic"], service: ["community", "volunteer", "humanitarian"],
    environment: ["climate", "sustainability", "environmental", "conservation"], climate: ["environment", "sustainability"],
    business: ["entrepreneurship", "finance", "economics", "startup"], startup: ["entrepreneurship", "business"],
    // reach
    abroad: ["international", "exchange", "travel", "worldwide"], international: ["worldwide", "global", "country"],
    global: ["worldwide", "international"], online: ["virtual", "online"], summer: ["summer", "residential", "seminar"],
  };

  // Keys are looked up after stemming (e.g. "physics" -> "physic"), so stem them the same way.
  const SYN = Object.fromEntries(Object.entries(SYNONYMS).map(([k, v]) => [stem(k), v]));

  function norm(s) {
    return String(s || "").toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "");
  }
  function stem(t) {
    if (t.length > 4 && t.endsWith("ies")) return t.slice(0, -3) + "y";
    if (t.length > 3 && t.endsWith("s") && !/(ss|us|is)$/.test(t)) return t.slice(0, -1);
    return t;
  }
  function tokens(s) {
    return (norm(s).replace(/['’]/g, "").match(/[a-z0-9]+/g) || [])
      .filter((t) => !STOP.has(t) && (t.length > 1 || /\d/.test(t))).map(stem);
  }

  // ---- reading the question -------------------------------------------------------------
  const TYPE_WORDS = [
    [/\bscholarships?\b/, ["scholarship"]],
    [/\binternships?\b|\bintern\b/, ["internship"]],
    [/\bfellowships?\b/, ["fellowship"]],
    [/\b(contests?|competitions?|olympiads?|challenges?|hackathons?)\b/, ["contest", "competition", "challenge"]],
    [/\bsummer (programs?|camps?)\b|\bcamps?\b|\bsummer\b/, ["summer"]],
  ];

  /** Pull age, grade, free/online, type and place out of a free-text question.
   *  `vocab` is every word used in the list (except locations); a word after "in"/"from" that
   *  isn't in it is read as a place, e.g. "scholarships for girls in Nigeria". */
  function parseIntent(q, types, vocab) {
    let s = " " + norm(q).replace(/[’']/g, "'") + " ";
    const out = { age: null, grade: null, gradeLabel: null, free: false, online: false, type: null, where: null, rest: "" };
    const take = (re, fn) => {
      const m = s.match(re);
      if (m && fn(m) !== false) s = s.replace(m[0], " ");
    };
    take(/\b(\d{1,2})\s*(?:-|\s)?\s*(?:years?|yrs?)\s*(?:-|\s)?\s*old\b|\b(\d{1,2})\s*(?:yo|y\/o)\b/, (m) => {
      const n = +(m[1] || m[2]); if (n < 10 || n > 19) return false; out.age = n;
    });
    if (out.age === null) {
      take(/\b(?:i'?m|i am|im|age[d]?)\s+(\d{1,2})\b(?!\s*(?:th|st|nd|rd))/, (m) => {
        const n = +m[1]; if (n < 10 || n > 19) return false; out.age = n;
      });
    }
    take(/\b(\d{1,2})(?:st|nd|rd|th)\s*grade(?:rs?)?\b|\bgrade\s*(\d{1,2})\b/, (m) => {
      const n = +(m[1] || m[2]); if (n < 5 || n > 12) return false; out.grade = n;
    });
    if (out.grade === null) {
      take(/\b(middle school|junior high)(?:ers?)?\b/, () => { out.grade = 8; out.gradeLabel = "Middle school"; });
    }
    if (out.grade === null) {
      const years = [[/\bfreshm[ae]n\b/, 9], [/\bsophomores?\b/, 10], [/\bjuniors?\b(?!\s+high)/, 11], [/\bseniors?\b/, 12]];
      for (const [re, g] of years) {
        if (re.test(s)) { out.grade = g; s = s.replace(re, " "); break; }
      }
    }
    take(/\bfree\b|\bno cost\b|\bfully funded\b/, () => { out.free = true; });
    take(/\b(online|virtual|remote)\b/, () => { out.online = true; });
    for (const [re, keys] of TYPE_WORDS) {
      const m = s.match(re);
      if (!m) continue;
      const hit = (types || []).find((t) => keys.some((k) => norm(t).includes(k)));
      if (hit) { out.type = hit; s = s.replace(m[0], " "); }
      break;
    }
    const loc = s.match(/\b(?:in|from|near|based in|live in|living in)\s+([a-z][a-z.-]*)(?:\s+([a-z][a-z.-]*))?/);
    if (loc) {
      const known = (w) => !w || STOP.has(w) || (vocab && vocab.has(stem(w)));
      if (!known(loc[1])) {
        const two = loc[2] && !known(loc[2]) && !STOP.has(loc[2]);
        out.where = two ? `${loc[1]} ${loc[2]}` : loc[1];
        s = s.replace(two ? `${loc[1]} ${loc[2]}` : loc[1], " ");
      }
    }
    out.rest = s.replace(/\s+/g, " ").trim();
    return out;
  }

  // ---- matching -------------------------------------------------------------------------
  const WEIGHTS = { name: 4, field: 3, type: 2, what_you_get: 1.5, who_can_apply: 1, where: 1, cost: 0.5 };

  function indexRecord(r) {
    const idx = {};
    for (const k of Object.keys(WEIGHTS)) idx[k] = tokens(r[k]);
    return idx;
  }

  function termMatches(tok, list) {
    return list.some((t) => t === tok || (tok.length >= 4 && t.startsWith(tok)) || (t.length >= 4 && tok.startsWith(t)));
  }

  /** Score one record. 0 means no match. Every query word must match something (directly or
   *  through a synonym), so long questions narrow results instead of matching everything. */
  function scoreRecord(r, qTokens, requireAll = true) {
    if (!qTokens.length) return 1;
    const idx = r._idx || (r._idx = indexRecord(r));
    let score = 0, matched = 0;
    for (const qt of qTokens) {
      const alts = [qt, ...(SYN[qt] || []).map(stem)];
      let best = 0;
      for (const [field, w] of Object.entries(WEIGHTS)) {
        for (let i = 0; i < alts.length; i++) {
          if (termMatches(alts[i], idx[field])) best = Math.max(best, i === 0 ? w : w * 0.6);
        }
      }
      if (best === 0 && requireAll) return 0;
      if (best > 0) matched++;
      score += best;
    }
    return matched ? score + 10 * matched : 0;  // more words matched always ranks higher
  }

  /** Conservative eligibility: only excluded when the sheet clearly rules the student out. */
  function eligible(r, age, grade) {
    if (age != null) {
      if (r.min_age != null && age < r.min_age) return false;
      if (r.max_age != null && age > r.max_age) return false;
    }
    if (grade != null) {
      if (r.min_grade != null && grade < r.min_grade) return false;
      if (r.max_grade != null && grade > r.max_grade) return false;
    }
    return true;
  }

  function matchesWhere(r, where) {
    if (!where) return true;
    const w = norm(r.where);
    return !w || w.includes(norm(where)) || r.is_worldwide || r.is_online;
  }

  /** Run a search. `f` holds the effective filters (UI controls merged with the question). */
  function search(records, text, f, requireAll = true) {
    const qTokens = tokens(text);
    const out = [];
    for (const r of records) {
      if (f.type && r.type !== f.type) continue;
      if (f.field && r.field !== f.field) continue;
      if (f.free && !r.is_free) continue;
      if (f.online && !r.is_online) continue;
      if (f.hideClosed && r.closed) continue;
      if (!eligible(r, f.age, f.grade)) continue;
      if (!matchesWhere(r, f.where)) continue;
      const s = scoreRecord(r, qTokens, requireAll);
      if (s > 0) out.push([s, r]);
    }
    const pick = (r) => (r.source === "gaap" ? 0 : 1);
    out.sort((a, b) => (b[0] - a[0]) || (a[1].closed - b[1].closed) || (pick(a[1]) - pick(b[1])) ||
                       a[1].name.localeCompare(b[1].name));
    return out.map((x) => x[1]);
  }

  // ---- page -----------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const state = { data: null, dismissed: new Set() };

  function safeUrl(u) {
    try {
      const url = new URL(u);
      return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
    } catch { return null; }
  }

  function el(tag, attrs, ...children) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") n.className = v; else n.setAttribute(k, v);
    }
    for (const c of children) if (c != null) n.append(c);  // strings become text nodes: no HTML injection
    return n;
  }

  function card(r, i) {
    const url = safeUrl(r.link);
    const check = r.link_check || {};
    const tag = (cls, text) => el("li", { class: "tag" + (cls ? " " + cls : "") }, text);
    const tags = el("ul", { class: "tags" },
      r.source === "gaap" ? tag("pick", "★ gaap pick") : null,
      r.is_free ? tag("free", "free") : null,
      r.is_online ? tag("", "online") : null,
      r.is_worldwide ? tag("", "open worldwide") : null,
      r.closed ? tag("closed", "🔒 closed for now") : null,
      check.status === "dead" ? tag("warn", "⚠ link may be broken") : null);
    const facts = el("dl", { class: "facts" });
    const add = (label, value, extra) => {
      if (!value) return;
      facts.append(el("dt", null, label), el("dd", null, value, extra || null));
    };
    add("who", r.who_can_apply);
    add("where", r.where);
    add("cost", r.cost);
    add("you get", r.what_you_get);
    add("deadline", r.usual_deadline,
        el("div", { class: "deadline-note" }, "Dates change every year. Confirm on the official site."));
    const actions = el("div", { class: "entry-actions" },
      url ? el("a", { class: "bracket", href: url, target: "_blank", rel: "noopener noreferrer" }, "[ visit official site ↗ ]") : null,
      r.source === "research" && r.verified ? el("span", { class: "checked" }, `details checked ${r.verified}`) : null,
      check.checked_at && check.status === "ok" ? el("span", { class: "checked" }, `link checked ${check.checked_at}`) : null);
    const title = url ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, r.name) : r.name;
    const kind = [r.type, r.field].filter(Boolean).join(" · ");
    const body = el("div", null, el("h3", null, title), kind ? el("p", { class: "kind" }, kind) : null,
                    tags.childElementCount ? tags : null, facts, actions);
    return el("li", { class: "entry" + (r.closed ? " closed" : "") },
              el("span", { class: "num", "aria-hidden": "true" }, String(i + 1).padStart(2, "0")), body);
  }

  function readControls() {
    const num = (v) => (v === "" ? null : +v);
    return {
      type: $("f-type").value, field: $("f-field").value, age: num($("f-age").value), grade: num($("f-grade").value),
      where: $("f-where").value.trim(), free: $("f-free").checked, online: $("f-online").checked, hideClosed: $("f-open").checked,
    };
  }

  function renderChips(intent) {
    const box = $("chips");
    box.replaceChildren();
    const chips = [];
    if (intent.age != null) chips.push(["age", `Age ${intent.age}`]);
    if (intent.grade != null) chips.push(["grade", intent.gradeLabel || `Grade ${intent.grade}`]);
    if (intent.where) chips.push(["where", `Near ${intent.where}`]);
    if (intent.free) chips.push(["free", "Free only"]);
    if (intent.online) chips.push(["online", "Online only"]);
    if (intent.type) chips.push(["type", intent.type]);
    const shown = chips.filter(([k]) => !state.dismissed.has(k));
    if (!shown.length) return;
    box.append(el("span", { class: "chip-note" }, "Using:"));
    for (const [key, label] of shown) {
      const x = el("button", { type: "button", "aria-label": `Remove ${label}` }, "×");
      x.addEventListener("click", () => { state.dismissed.add(key); update(); });
      box.append(el("span", { class: "chip" }, label, x));
    }
  }

  function update() {
    if (!state.data) return;
    const q = $("q").value;
    const intent = parseIntent(q, state.data.types, state.vocab);
    const ui = readControls();
    const use = (k) => !state.dismissed.has(k);
    // Controls set by hand win; otherwise use what the question says.
    const f = {
      ...ui,
      age: ui.age ?? (use("age") ? intent.age : null),
      grade: ui.grade ?? (use("grade") ? intent.grade : null),
      free: ui.free || (use("free") && intent.free),
      online: ui.online || (use("online") && intent.online),
      type: ui.type || (use("type") ? intent.type || "" : ""),
      where: ui.where || (use("where") ? intent.where || "" : ""),
    };
    renderChips(intent);
    const text = intent.rest;
    let results = search(state.data.opportunities, text, f);
    let relaxed = false;
    if (!results.length && text) {          // nothing matched every word: show the closest matches
      results = search(state.data.opportunities, text, f, false);
      relaxed = results.length > 0;
    }
    const list = $("results");
    list.replaceChildren(...results.map((r, i) => card(r, i)));
    const n = results.length;
    $("count").textContent = relaxed
      ? `No exact match for every word: ${n} close ${n === 1 ? "match" : "matches"}`
      : `${n} ${n === 1 ? "opportunity" : "opportunities"}`;
    $("empty").hidden = n > 0;
  }

  function fillSelect(id, values, label = (v) => v) {
    const s = $(id);
    for (const v of values) s.append(el("option", { value: String(v) }, label(v)));
  }

  async function init() {
    const cfg = window.GAAP_CONFIG || {};
    const suggest = cfg.suggestUrl && safeUrl(cfg.suggestUrl);
    document.querySelectorAll(".suggest-link").forEach((a) => { if (suggest) a.href = suggest; });
    document.querySelectorAll(".suggest-only").forEach((n) => { n.hidden = !suggest; });
    document.querySelectorAll(".no-suggest").forEach((n) => { n.hidden = !!suggest; });
    const home = cfg.homeUrl && safeUrl(cfg.homeUrl);
    if (home) document.querySelectorAll(".home-link").forEach((a) => { a.href = home; });
    // ?embed=1: compact version for an "Embed code" block on another site
    if (new URLSearchParams(location.search).has("embed")) {
      document.documentElement.classList.add("embed");
      $("embed-open").hidden = false;
      $("fullscreen-link").href = location.pathname;
    }
    if (window.matchMedia && window.matchMedia("(max-width: 560px)").matches) {
      document.querySelector("details.filters").open = false;  // phones: results first, filters on tap
    }
    try {
      const res = await fetch("data/opportunities.json", { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.data = await res.json();
    } catch (e) {
      $("count").textContent = "Couldn't load the list right now. Please refresh the page.";
      return;
    }
    state.vocab = new Set();
    for (const r of state.data.opportunities) {
      for (const k of ["name", "type", "field", "who_can_apply", "what_you_get", "cost"]) for (const t of tokens(r[k])) state.vocab.add(t);
    }
    fillSelect("f-type", state.data.types);
    fillSelect("f-field", state.data.fields);
    fillSelect("f-age", [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    fillSelect("f-grade", [6, 7, 8, 9, 10, 11, 12], (g) => `Grade ${g}`);
    $("sample-banner").hidden = !state.data.sample;
    $("updated").textContent = `Updated ${state.data.generated_at}`;
    $("search-form").addEventListener("submit", (e) => { e.preventDefault(); update(); });
    let t;
    $("q").addEventListener("input", () => { state.dismissed.clear(); clearTimeout(t); t = setTimeout(update, 150); });
    for (const id of ["f-type", "f-field", "f-age", "f-grade", "f-free", "f-online", "f-open"]) $(id).addEventListener("change", update);
    $("f-where").addEventListener("input", () => { clearTimeout(t); t = setTimeout(update, 150); });
    $("reset").addEventListener("click", () => {
      $("q").value = ""; $("f-where").value = "";
      for (const id of ["f-type", "f-field", "f-age", "f-grade"]) $(id).value = "";
      for (const id of ["f-free", "f-online", "f-open"]) $(id).checked = false;
      state.dismissed.clear(); update();
    });
    update();
  }

  // Exposed for testing in the browser console.
  window.GAAPFinder = { parseIntent, tokens, scoreRecord, eligible, search, matchesWhere };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
