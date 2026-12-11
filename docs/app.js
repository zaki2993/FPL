/* FPL Forecast: shows docs/team.json and docs/predictions.csv. No build step, no dependencies. */
(function () {
  "use strict";

  /* ---------- Constants ---------- */
  const SHIRT = "M15 3h6c1 2.6 2.9 4 5 4s4-1.4 5-4h6l12 8-5 9-6-3.4V45H14V16.6L8 20l-5-9z";
  const NECK = "M21 3c1 2.6 2.9 4 5 4s4-1.4 5-4";
  const CUFFS = "M3 11l5 9M49 11l-5 9";
  const SLEEVES = "M15 3 3 11l5 9 6-3.4L15.5 8z M37 3l12 8-5 9-6-3.4L36.5 8z";

  // The home shirt of each club: body, optional stripes or sleeves, and the neck and cuff trim.
  const KITS = {
    ARS: { body: "#db0007", sleeve: "#ffffff", trim: "#ffffff" },
    AVL: { body: "#670e36", sleeve: "#95bfe5", trim: "#95bfe5" },
    BHA: { body: "#ffffff", stripe: "#0057b8", trim: "#0057b8" },
    BOU: { body: "#da291c", stripe: "#111111", trim: "#111111" },
    BRE: { body: "#e30613", stripe: "#ffffff", trim: "#111111" },
    CHE: { body: "#034694", trim: "#ffffff" },
    COV: { body: "#6cace4", trim: "#0f2340" },
    CRY: { body: "#1b458f", stripe: "#c4122e", trim: "#c4122e" },
    EVE: { body: "#003399", trim: "#ffffff" },
    FUL: { body: "#ffffff", trim: "#111111" },
    HUL: { body: "#f5a12d", stripe: "#111111", trim: "#111111" },
    IPS: { body: "#0044a9", trim: "#ffffff" },
    LEE: { body: "#ffffff", trim: "#1d428a" },
    LIV: { body: "#c8102e", trim: "#ffffff" },
    MCI: { body: "#6cabdd", trim: "#ffffff" },
    MUN: { body: "#da291c", trim: "#111111" },
    NEW: { body: "#ffffff", stripe: "#111111", trim: "#111111" },
    NFO: { body: "#dd0000", trim: "#ffffff" },
    SUN: { body: "#ffffff", stripe: "#eb172b", trim: "#eb172b" },
    TOT: { body: "#ffffff", trim: "#132257" },
    default: { body: "#f7faf7", trim: "#24553a" },
  };

  const POS_NAME = { GK: "Goalkeeper", DEF: "Defender", MID: "Midfielder", FWD: "Forward" };
  const TABS = ["squad", "players", "fixtures", "about"];
  const ICON_CLOSE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>';
  const ICON_SORT = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 4.5 6 8l3.5-3.5" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  /* ---------- Helpers ---------- */
  const $ = (id) => document.getElementById(id);

  // Build an element. `html` is only for markup made in this file (shirts, icons), never for data.
  function h(tag, attrs, ...kids) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "html") node.innerHTML = v;
        else node.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const kid of kids.flat()) {
      if (kid !== null && kid !== undefined && kid !== false) node.append(kid);
    }
    return node;
  }

  const pts = (v) => Number(v || 0).toFixed(1);
  const money = (v) => `£${Number(v).toFixed(1)}m`;

  function fmtDeadline(iso) {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const day = d.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
    const time = d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
    return `${day}, ${time}`;
  }

  function fmtDay(iso) {
    // "2026-12-06" is a calendar day. new Date() would read it as UTC midnight and show the day before west of UTC.
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso || "");
    const d = m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : new Date(iso);
    if (Number.isNaN(d.getTime())) return iso || "";
    return d.toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });
  }

  function showMsg(id, text) {
    const box = $(id);
    box.textContent = text;
    box.hidden = false;
  }

  /* ---------- State ---------- */
  const CACHE_KEY = `fpl-forecast:v1:${location.pathname}`;
  const state = {
    team: null,
    track: null,
    gws: [],
    players: [],
    byCode: new Map(),
    roles: new Map(),
    clubs: [],
    heatMax: 1,
    tab: "squad",
    pos: "ALL",
    search: "",
    maxPrice: null,
    sortKey: "pred_0",
    sortDir: -1,
    clubSortKey: "total",
    clubSortDir: -1,
    deadline: null,
    heading: "Loading",
    deadlineReady: false,
    ready: false,
    controlsReady: false,
    rendered: { squad: false, players: false, fixtures: false },
    hasStart: false,
  };

  function readCache() {
    try {
      const raw = localStorage.getItem(CACHE_KEY);
      if (!raw) return null;
      const obj = JSON.parse(raw);
      return obj && typeof obj.team === "string" && typeof obj.csv === "string" ? obj : null;
    } catch { return null; }
  }

  function writeCache(team, csv, track) {
    try {
      localStorage.setItem(CACHE_KEY, JSON.stringify({ team, csv, track }));
    } catch { /* ignore quota or private mode */ }
  }

  /* ---------- Kits ---------- */
  function buildKits() {
    const symbols = Object.entries(KITS).map(([id, k]) => {
      let fill = `<rect width="52" height="48" fill="${k.body}"/>`;
      if (k.stripe) {
        for (const x of [17.43, 24.29, 31.14]) fill += `<rect x="${x}" width="3.43" height="48" fill="${k.stripe}"/>`;
      }
      if (k.sleeve) fill += `<path d="${SLEEVES}" fill="${k.sleeve}"/>`;
      return `<symbol id="kit-${id}" viewBox="0 0 52 48">`
        + `<g clip-path="url(#shirt-clip)">${fill}</g>`
        + `<path d="${CUFFS}" stroke="${k.trim}" stroke-width="2.4" fill="none"/>`
        + `<path d="${NECK}" stroke="${k.trim}" stroke-width="2.2" fill="none" stroke-linecap="round"/>`
        + `<path d="${SHIRT}" fill="none" stroke="rgba(16,36,24,0.45)" stroke-width="1.5" stroke-linejoin="round"/>`
        + `</symbol>`;
    });
    $("kits").insertAdjacentHTML("beforeend", symbols.join(""));
  }

  // A club shirt. With a label, the label sits on the chest in a dark patch (readable on any kit).
  function shirt(club, label, cls) {
    const id = KITS[club] && club !== "default" ? club : "default";
    const patch = label === null || label === undefined ? ""
      : `<rect class="shirt-pill" x="12" y="22" width="28" height="15" rx="5.5"/>`
        + `<text class="shirt-text" x="26" y="33.2" text-anchor="middle">${label}</text>`;
    return `<svg class="${cls}" viewBox="0 0 52 48" aria-hidden="true" focusable="false"><use href="#kit-${id}"/>${patch}</svg>`;
  }

  /* ---------- CSV ---------- */
  function parseCSV(text) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    let justClosedQuote = false;
    const endRow = () => {
      row.push(field);
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
      field = "";
    };
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (inQuotes) {
        if (c === '"') {
          if (text[i + 1] === '"') {
            field += '"';
            i++;
          } else {
            inQuotes = false;
            justClosedQuote = true;
          }
        } else {
          field += c;
        }
      } else if (justClosedQuote) {
        if (c === ",") {
          row.push(field);
          field = "";
          justClosedQuote = false;
        } else if (c === "\r") {
          continue;
        } else if (c === "\n") {
          endRow();
          justClosedQuote = false;
        } else {
          throw new Error("Malformed CSV: unexpected character after closing quote");
        }
      } else if (c === '"') {
        if (field !== "") throw new Error("Malformed CSV: unescaped quote inside field");
        inQuotes = true;
      } else if (c === ",") {
        row.push(field);
        field = "";
      } else if (c === "\r") {
        continue;
      } else if (c === "\n") {
        endRow();
      } else {
        field += c;
      }
    }
    if (inQuotes) throw new Error("Malformed CSV: unterminated quote");
    if (field !== "" || row.length > 0 || justClosedQuote) endRow();
    if (!rows.length) return [];
    const headers = rows[0];
    const seen = new Set();
    for (const name of headers) {
      if (seen.has(name)) throw new Error(`Malformed CSV: duplicate header "${name}"`);
      seen.add(name);
    }
    const out = [];
    for (let r = 1; r < rows.length; r++) {
      if (rows[r].length !== headers.length) {
        throw new Error(`Malformed CSV row ${r + 1}: expected ${headers.length} columns, got ${rows[r].length}`);
      }
      const obj = {};
      headers.forEach((name, i) => { obj[name] = rows[r][i]; });
      out.push(obj);
    }
    return out;
  }

  /* ---------- Data ---------- */
  function checkSync(rows, team) {
    if (!team.run_id) throw new Error("Invalid team.json: missing run_id.");
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (!r.run_id || r.run_id !== team.run_id) {
        throw new Error(`Out-of-sync outputs at row ${i + 2}: team.json (${team.run_id}) does not match predictions.csv (${r.run_id || "missing"}).`);
      }
      if (team.next_gw !== null && team.next_gw !== undefined) {
        if (!/^\d+$/.test(r.next_gw) || Number(r.next_gw) !== team.next_gw) {
          throw new Error(`Out-of-sync outputs at row ${i + 2}: team.json is GW${team.next_gw} but predictions.csv has "${r.next_gw}".`);
        }
      }
    }
  }

  function mapPlayers(rows) {
    return rows.map((r) => {
      const price = parseFloat(r.price) || 0;
      const rawChance = r.chance === "" || r.chance === undefined ? null : parseInt(r.chance, 10);
      const chance = rawChance !== null && Number.isFinite(rawChance) ? rawChance : null;
      const p = {
        code: parseInt(r.code, 10) || 0,
        name: r.name || "",
        full_name: r.full_name || "",
        club: r.club || "",
        club_short: r.club_short || "",
        position: r.position || "",
        price,
        status: r.status || "",
        chance,
        news: r.news || "",
        // The % chance to start the first match of the next gameweek. Null: no match, or an older CSV without it.
        start: /^\d+$/.test(r.start_0 || "") ? parseInt(r.start_0, 10) : null,
        buyable: String(r.buyable).toLowerCase() === "true",
        pred_0: parseFloat(r.pred_0) || 0,
      };
      let total = 0;
      state.gws.forEach((_, i) => {
        const v = parseFloat(r[`pred_${i}`]) || 0;
        p[`pred_${i}`] = v;
        p[`opp_${i}`] = r[`opp_${i}`] || "BLANK";
        total += v;
      });
      p.pred_total = total;
      return p;
    });
  }

  // One row for each club: the opponent in each gameweek, and the predicted points of its 11 best players.
  function buildClubs() {
    const by = new Map();
    for (const p of state.players) {
      if (!by.has(p.club_short)) by.set(p.club_short, { short: p.club_short, name: p.club, players: [] });
      by.get(p.club_short).players.push(p);
    }
    const clubs = [];
    for (const c of by.values()) {
      const cells = state.gws.map((_, i) => {
        const top = c.players.map((p) => p[`pred_${i}`]).sort((a, b) => b - a).slice(0, 11);
        const opp = c.players[0][`opp_${i}`];
        return { opp, blank: opp === "BLANK", value: top.reduce((s, v) => s + v, 0) };
      });
      clubs.push({ short: c.short, name: c.name, cells, total: cells.reduce((s, x) => s + x.value, 0) });
    }
    state.clubs = clubs;
  }

  function availability(p) {
    if (p.chance === null) return { cls: "chance-doubt", tag: "?", text: p.news || "No news about this player.", label: "availability unknown" };
    if (p.status === "a" && p.chance === 100) return { cls: "chance-fit", tag: "100%", text: p.news || "No injury news.", label: "" };
    if (p.chance > 0) return { cls: "chance-doubt", tag: `${p.chance}%`, text: p.news || "Doubtful for the next match.", label: `${p.chance}% chance of playing` };
    const tag = p.status === "s" ? "Banned" : p.status === "u" ? "Left" : "Out";
    const label = tag === "Banned" ? "banned" : tag === "Left" ? "left the club" : "out";
    return { cls: "chance-out", tag, text: p.news || "Not available.", label };
  }

  // Betting odds of the first gameweek. The live run counts the matches that have odds (team.json "odds").
  function oddsInfo() {
    const o = state.team && state.team.odds;
    const gw = state.gws.length ? `GW${state.gws[0]}` : "";
    if (gw && o && o.fixtures === 0) return { kind: "blank", gw };
    if (!gw || !o || !(o.fixtures > 0) || !(o.with_odds >= 0)) return { kind: "unknown", gw };
    if (o.with_odds >= o.fixtures) return { kind: "all", gw };
    if (o.with_odds === 0) return { kind: "none", gw };
    return { kind: "some", gw, text: `Betting odds exist for ${o.with_odds} of ${o.fixtures} matches in ${gw}. The other matches use past results instead.` };
  }

  // A note only when the odds are missing. In a normal week the table needs no note.
  function horizonNote() {
    const i = oddsInfo();
    if (!i.gw) return "";
    if (i.kind === "blank") return `No matches in ${i.gw}.`;
    if (i.kind === "none") return `No betting odds for ${i.gw} yet. The model rates the matches from past results instead.`;
    if (i.kind === "some") return i.text;
    return "";
  }

  function oppLines(opp, tag, cls) {
    if (opp === "BLANK") return [h(tag, { class: cls }, "No match")];
    return opp.split(", ").map((o) => h(tag, { class: cls }, o));
  }

  /* ---------- Masthead and countdown ---------- */
  function renderTitle() {
    const about = state.tab === "about";
    $("gw-title").textContent = about ? "About" : state.heading;
    $("deadline-row").hidden = about || !state.deadlineReady;
  }

  function renderMasthead() {
    const t = state.team;
    $("error-box").hidden = true;
    $("warn-box").hidden = true;
    state.heading = t.next_gw ? `Gameweek ${t.next_gw}` : "No more deadlines";
    state.deadlineReady = true;
    document.title = t.next_gw ? `FPL Forecast: Gameweek ${t.next_gw}` : "FPL Forecast";
    const row = $("deadline-row");
    if (t.deadline) {
      state.deadline = new Date(t.deadline);
      $("deadline-time").textContent = fmtDeadline(t.deadline);
      $("deadline-time").setAttribute("datetime", t.deadline);
      tickCountdown();
      if (!Number.isNaN(state.deadline.getTime()) && state.deadline.getTime() < Date.now()) {
        showMsg("warn-box", `This team is for gameweek ${t.next_gw}, and its deadline has passed. New predictions come before the next deadline.`);
      }
    } else {
      row.textContent = `The ${t.season} season has no more deadlines.`;
    }
    $("footer-text").textContent = `Predictions made ${fmtDay(t.updated)} from data of ${fmtDay(t.data_date)}.`;
    renderTitle();
  }

  function tickCountdown() {
    const el = $("countdown");
    if (!state.deadline || Number.isNaN(state.deadline.getTime())) return;
    const ms = state.deadline.getTime() - Date.now();
    const mins = Math.floor(ms / 60000);
    let text;
    if (ms <= 0) text = "Passed";
    else if (mins >= 1440) text = `${Math.floor(mins / 1440)}d ${Math.floor((mins % 1440) / 60)}h left`;
    else if (mins >= 60) text = `${Math.floor(mins / 60)}h ${mins % 60}m left`;
    else text = `${Math.max(mins, 1)}m left`;
    el.textContent = text;
    el.classList.toggle("is-passed", ms <= 0);
    el.classList.toggle("is-soon", ms > 0 && mins < 1440);
  }

  /* ---------- Best team ---------- */
  function tokenButton(p) {
    const role = p.is_captain ? "captain" : p.is_vice ? "vice-captain" : "";
    const label = `${p.full_name || p.name}, ${POS_NAME[p.position] || p.position}, ${p.club}, `
      + `${pts(p.pred_0)} predicted points, ${p.opp_0 || "no match"}${role ? `, ${role}` : ""}. Show details`;
    const btn = h("button", {
      class: "token" + (p.is_captain ? " is-captain" : ""),
      type: "button",
      "data-player": p.code,
      "data-pop": "side",
      "aria-haspopup": "dialog",
      "aria-label": label,
    });
    const kit = h("span", { class: "shirt", html: shirt(p.club_short, pts(p.pred_0), "shirt-svg") });
    if (p.is_captain) kit.append(h("span", { class: "armband", "aria-hidden": "true" }, "C"));
    else if (p.is_vice) kit.append(h("span", { class: "armband vice", "aria-hidden": "true" }, "V"));
    if (p.chance !== null && p.chance !== undefined && p.chance < 100) {
      kit.append(h("span", { class: "doubt", "aria-hidden": "true" }, `${p.chance}%`));
    }
    btn.append(kit, h("span", { class: "plate" },
      h("span", { class: "plate-name" }, p.name),
      h("span", { class: "plate-opp" }, p.opp_0 && p.opp_0 !== "BLANK" ? p.opp_0 : "No match")));
    return btn;
  }

  function sheetRow(label, value, soft) {
    const dd = h("dd", null, value);
    if (soft) dd.append(h("span", { class: "soft" }, ` ${soft}`));
    return h("div", { class: "sheet-row" }, h("dt", null, label), dd);
  }

  function renderSquad() {
    const t = state.team;
    const notice = $("squad-notice");
    const body = $("squad-body");
    const ok = t.status === "ok" && Array.isArray(t.starters) && t.starters.length > 0;
    for (const id of ["squad-lede", "pitch-col", "side-col"]) $(id).hidden = !ok;
    $("squad-grid").classList.toggle("only-track", !ok);
    if (!ok) {
      notice.textContent = t.status === "season_complete"
        ? `All deadlines of the ${t.season} season have passed. There is no team to pick.`
        : `No team plays in gameweek ${t.next_gw}. Open All players to see the predictions for the later gameweeks.`;
      notice.hidden = false;
      renderTrack();  // the record stays visible, for example after the last deadline
      body.hidden = trackRows().length === 0;
      return;
    }
    notice.hidden = true;
    body.hidden = false;

    const pitch = $("pitch");
    pitch.querySelectorAll(".line").forEach((n) => n.remove());
    [["GK", "Goalkeeper"], ["DEF", "Defenders"], ["MID", "Midfielders"], ["FWD", "Forwards"]].forEach(([pos, name]) => {
      const row = h("div", { class: "line", role: "group", "aria-label": name });
      t.starters.filter((p) => p.position === pos).forEach((p) => row.append(tokenButton(p)));
      pitch.append(row);
    });
    $("bench-row").replaceChildren(...t.bench.map((p) => tokenButton(p)));

    const cap = t.starters.find((p) => p.is_captain);
    const vice = t.starters.find((p) => p.is_vice);
    const odds = oddsInfo();
    const oddsLine = odds.kind === "none" ? `No betting odds for ${odds.gw} yet. This team rates the matches from past results.`
      : odds.kind === "some" ? odds.text : null;
    const sheet = $("sheet");
    sheet.replaceChildren(
      h("div", { class: "sheet-total" },
        h("div", { class: "sheet-total-label" }, "Expected points",
          h("span", { class: "sheet-total-sub" }, "Starting 11, captain counts twice")),
        h("div", { class: "sheet-total-value" }, pts(t.expected_points))),
      h("dl", null,
        sheetRow("Captain", cap ? cap.name : "None", cap ? `${pts(cap.pred_0)} × 2` : ""),
        sheetRow("Vice-captain", vice ? vice.name : "None", vice ? pts(vice.pred_0) : ""),
        sheetRow("Squad cost", money(t.cost), `of £${Number(t.budget).toFixed(0)}m`)),
      oddsLine ? h("p", { class: "sheet-foot sheet-warn" }, oddsLine) : null);
    renderPicks();
    renderTrack();
  }

  function renderPicks() {
    const list = $("picks");
    list.replaceChildren();
    const top = state.players
      .filter((p) => p.buyable && p.pred_0 > 0)
      .sort((a, b) => b.pred_0 - a.pred_0 || a.code - b.code)
      .slice(0, 3);
    top.forEach((p, i) => {
      const name = h("span", { class: "pick-name" }, p.name);
      if (p.code === state.team.captain) name.append(h("span", { class: "tag" }, "Captain"));
      const opp = p.opp_0 === "BLANK" ? "No match" : p.opp_0;
      list.append(h("li", null, h("button", {
        class: "pick", type: "button", "data-player": p.code, "data-pop": "side", "aria-haspopup": "dialog",
        "aria-label": `${p.name}, ${p.club}, ${pts(p.pred_0)} predicted points. Show details`,
      },
      h("span", { class: "pick-rank", "aria-hidden": "true" }, i + 1),
      h("span", { class: "pick-shirt", html: shirt(p.club_short, null, "pick-shirt") }),
      h("span", null, name, h("span", { class: "pick-meta" }, `${p.club}, ${opp}`)),
      h("span", { class: "pick-pts" }, pts(p.pred_0)))));
    });
  }

  function trackRows() {
    return state.track && state.track.season === state.team.season && Array.isArray(state.track.gameweeks)
      ? state.track.gameweeks : [];
  }

  function renderTrack() {
    const body = $("track-body");
    body.replaceChildren();
    const rows = trackRows();
    $("track").classList.toggle("is-empty", !rows.length);
    if (!rows.length) {
      const gw = state.team.next_gw;
      body.append(h("p", { class: "track-note" }, gw
        ? `The track record starts when gameweek ${gw} ends.`
        : "The track record starts when the first published gameweek ends."));
      return;
    }
    const sorted = [...rows].sort((a, b) => b.gw - a.gw);
    let real = 0;
    let realCompared = 0;
    let average = 0;
    let weeksCompared = 0;
    let replays = false;
    const tbody = h("tbody");
    for (const r of sorted) {
      const replay = r.mode === "replay";
      replays = replays || replay;
      const diff = r.average === null || r.average === undefined ? null : r.real - r.average;
      tbody.append(h("tr", null,
        h("th", { scope: "row" }, `GW${r.gw}${replay ? "*" : ""}`),
        h("td", { class: "num" }, pts(r.predicted)),
        h("td", { class: "num track-real" }, r.real),
        h("td", { class: "num" }, r.average ?? "?"),
        h("td", { class: "num " + (diff === null ? "" : diff >= 0 ? "gain-up" : "gain-down") },
          diff === null ? "?" : `${diff >= 0 ? "+" : "−"}${Math.abs(diff)}`)));
      real += Number(r.real) || 0;
      if (diff !== null) {
        realCompared += Number(r.real) || 0;
        average += Number(r.average);
        weeksCompared += 1;
      }
    }
    const head = h("tr", null, ...[["Gameweek", false], ["Predicted", true], ["Real", true], ["FPL average", true], ["Difference", true]]
      .map(([label, num]) => h("th", { class: num ? "num" : "", scope: "col" }, label)));
    body.append(h("table", { class: "track-table" }, h("thead", null, head), tbody));

    const gain = realCompared - average;
    const total = h("p", { class: "track-total" },
      `${rows.length} ${rows.length === 1 ? "gameweek" : "gameweeks"}: ${real} real points. `);
    if (weeksCompared > 0) {
      total.append(h("span", { class: gain >= 0 ? "gain-up" : "gain-down" },
        `${Math.abs(gain)} ${gain >= 0 ? "more" : "fewer"} than the FPL average`
        + `${weeksCompared < rows.length ? ` in the ${weeksCompared} ${weeksCompared === 1 ? "week" : "weeks"} with an average` : ""}.`));
    }
    body.append(total);
    if (replays) {
      body.append(h("p", { class: "track-note" }, "* Replay: made after the deadline, from data saved before the deadline."));
    }
    body.append(h("p", { class: "track-note" },
      "The best team is chosen again each week, with no transfer limit. A real FPL manager gets 1 free transfer a week, so the average is not an equal comparison."));
  }

  /* ---------- Tables ---------- */
  function renderHead(rowId, cols, sortKey, sortDir, onSort, restoreKey) {
    const tr = $(rowId);
    tr.replaceChildren();
    let focusBtn = null;
    for (const col of cols) {
      const sorted = col.sortable && sortKey === col.key;
      const th = h("th", {
        class: [col.num ? "num" : "", col.cls || "", col.sortable ? "" : "plain"].filter(Boolean).join(" "),
        scope: "col",
        "aria-sort": col.sortable ? (sorted ? (sortDir < 0 ? "descending" : "ascending") : "none") : null,
      });
      if (col.sortable) {
        const btn = h("button", { class: "sort-btn", type: "button" }, h("span", null, col.label));
        btn.insertAdjacentHTML("beforeend", ICON_SORT);
        btn.addEventListener("click", () => onSort(col));
        if (restoreKey === col.key) focusBtn = btn;
        th.append(btn);
      } else {
        th.textContent = col.label;
      }
      tr.append(th);
    }
    if (focusBtn) focusBtn.focus();
  }

  function playerColumns() {
    const n = state.gws.length;
    const cols = [
      { key: "name", label: "Player", sortable: true, cls: "col-player" },
      { key: "price", label: "Price", num: true, sortable: true, cls: "hide-sm" },
    ];
    if (state.hasStart) cols.push({ key: "start", label: "Start", num: true, sortable: true });
    if (n >= 2) cols.push({ key: "pred_total", label: `Next ${n}`, num: true, sortable: true, cls: "col-total" });
    state.gws.forEach((gw, i) => cols.push({ key: `pred_${i}`, label: `GW${gw}`, num: true, sortable: true, heat: true, cls: "ctr", i }));
    return cols;
  }

  function playerCell(col, p) {
    const cls = [col.num ? "num" : "", col.cls || ""].filter(Boolean).join(" ");
    switch (col.key) {
      case "name": {
        const a = availability(p);
        const top = h("span", { class: "who-top" }, h("span", { class: "who-name" }, p.name));
        if (a.cls !== "chance-fit") top.append(h("span", { class: `chance ${a.cls}` }, a.tag));
        // A wide screen shows the position beside the club (the price has a column). A phone shows it on a second line.
        const sub = h("span", { class: "who-club" }, p.club, h("span", { class: "lg-only" }, ` · ${p.position}`));
        const text = h("span", { class: "who-text" }, top, sub, h("span", { class: "who-club sm-only" }, `${p.position} · ${money(p.price)}`));
        if (p.news) text.append(h("span", { class: "p-news" }, p.news));
        const label = `${p.full_name || p.name}, ${p.club}${a.label ? `, ${a.label}` : ""}. Show details`;
        return h("th", { class: cls, scope: "row" },
          h("button", { class: "who", type: "button", "aria-haspopup": "dialog", "aria-label": label },
            h("span", { html: shirt(p.club_short, null, "who-shirt") }), text));
      }
      case "price":
        return h("td", { class: cls }, money(p.price));
      case "start": {
        // Only a rotation risk stands out: regular starters sit at 90-99%, bench players under 50%.
        const risk = p.start === null || p.start >= 90 ? "start-ok" : p.start >= 50 ? "start-doubt" : "";
        return h("td", { class: [cls, risk].filter(Boolean).join(" ") }, p.start === null ? "–" : `${p.start}%`);
      }
      default: {
        if (col.heat) {
          const v = p[col.key];
          const td = h("td", { class: "heat" },
            h("span", { class: "cell" }, h("b", null, pts(v)), ...oppLines(p[`opp_${col.i}`], "small", p[`opp_${col.i}`] === "BLANK" ? "blank" : "")));
          td.style.setProperty("--h", Math.min(v / state.heatMax, 1).toFixed(3));
          return td;
        }
        return h("td", { class: cls }, pts(p[col.key]));
      }
    }
  }

  function renderPlayers(restoreKey) {
    const cols = playerColumns();
    renderHead("table-head", cols, state.sortKey, state.sortDir, (col) => {
      if (state.sortKey === col.key) {
        state.sortDir *= -1;
      } else {
        state.sortKey = col.key;
        state.sortDir = col.num || col.descFirst ? -1 : 1;
      }
      renderPlayers(col.key);
    }, restoreKey);

    const q = state.search.trim().toLowerCase();
    const rows = state.players.filter((p) => {
      if (state.pos !== "ALL" && p.position !== state.pos) return false;
      // Players who are out are hidden, unless the search names them.
      if (!q && (!p.buyable || (p.chance === 0 && p.pred_total === 0))) return false;
      if (state.maxPrice !== null && p.price > state.maxPrice) return false;
      if (q && !`${p.name} ${p.full_name} ${p.club} ${p.club_short}`.toLowerCase().includes(q)) return false;
      return true;
    });
    const key = state.sortKey;
    const dir = state.sortDir;
    rows.sort((a, b) => {
      const av = a[key];
      const bv = b[key];
      // A player with no start chance (no match) is last in both directions.
      if (av === null || bv === null) return (av === null) - (bv === null) || a.code - b.code;
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir || a.code - b.code;
      return String(av).localeCompare(String(bv)) * dir || a.code - b.code;
    });

    $("row-count").textContent = `${rows.length} ${rows.length === 1 ? "player" : "players"}`;
    $("horizon-note").textContent = horizonNote();

    const frag = document.createDocumentFragment();
    if (!rows.length) {
      frag.append(h("tr", { class: "empty-row" },
        h("td", { colspan: cols.length }, "No player matches these filters. Clear the search or raise the max price.")));
    }
    rows.forEach((p) => {
      const tr = h("tr", { "data-player": p.code, "data-pop": "below" });
      for (const col of cols) tr.append(playerCell(col, p));
      frag.append(tr);
    });
    $("table-body").replaceChildren(frag);
  }

  function renderClubs(restoreKey) {
    const n = state.gws.length;
    $("fixtures-lede").textContent = n
      ? `The opponent of each club in the next ${n} gameweeks. The shade shows the predicted points of the club's 11 best players: darker green means more points.`
      : "There are no upcoming gameweeks to show.";
    if (!n) {
      $("club-head").replaceChildren();
      $("club-body").replaceChildren();
      return;
    }
    const hasTotal = n >= 2;
    if (!hasTotal && state.clubSortKey === "total") state.clubSortKey = "gw0";
    const cols = [{ key: "name", label: "Club", sortable: true, cls: "col-player" }];
    if (hasTotal) cols.push({ key: "total", label: `Next ${n}`, sortable: true, num: true, cls: "col-total" });
    state.gws.forEach((gw, i) => cols.push({ key: `gw${i}`, label: `GW${gw}`, sortable: true, num: true, cls: "ctr", i }));
    renderHead("club-head", cols, state.clubSortKey, state.clubSortDir, (col) => {
      if (state.clubSortKey === col.key) {
        state.clubSortDir *= -1;
      } else {
        state.clubSortKey = col.key;
        state.clubSortDir = col.num ? -1 : 1;
      }
      renderClubs(col.key);
    }, restoreKey);

    const key = state.clubSortKey;
    const dir = state.clubSortDir;
    const value = (c) => (key === "name" ? c.name : key === "total" ? c.total : c.cells[Number(key.slice(2))].value);
    const clubs = [...state.clubs].sort((a, b) => {
      const av = value(a);
      const bv = value(b);
      return (typeof av === "number" ? av - bv : String(av).localeCompare(String(bv))) * dir || a.name.localeCompare(b.name);
    });

    const live = state.clubs.flatMap((c) => c.cells).filter((x) => !x.blank).map((x) => x.value);
    const lo = Math.min(...live);
    const hi = Math.max(...live);
    const frag = document.createDocumentFragment();
    for (const c of clubs) {
      const tr = h("tr", { class: "no-click" });
      tr.append(h("th", { class: "col-player", scope: "row" },
        h("span", { class: "club-cell" }, h("span", { html: shirt(c.short, null, "who-shirt") }), c.name)));
      if (hasTotal) tr.append(h("td", { class: "num col-total" }, pts(c.total)));
      for (const cell of c.cells) {
        const double = !cell.blank && cell.opp.includes(",");
        const fx = h("span", { class: "fx" },
          ...oppLines(cell.opp, "b", cell.blank ? "blank" : ""),
          double ? h("span", { class: "dgw" }, "Double") : null,
          cell.blank ? null : h("small", null, pts(cell.value)));
        const td = h("td", { class: "heat" }, fx);
        td.style.setProperty("--h", cell.blank || hi === lo ? "0" : ((cell.value - lo) / (hi - lo)).toFixed(3));
        tr.append(td);
      }
      frag.append(tr);
    }
    $("club-body").replaceChildren(frag);
  }

  /* ---------- Player details ---------- */
  const pop = $("player-pop");
  const canPop = typeof pop.showPopover === "function";
  const popOpen = () => canPop && pop.matches(":popover-open");
  let popTrigger = null;
  let lastClose = { el: null, at: 0 };

  function renderPop(p) {
    const gws = state.gws;
    const vals = gws.map((_, i) => p[`pred_${i}`]);
    const max = Math.max(...vals, 1);
    const a = availability(p);
    const roleText = {
      captain: "Captain of the best team",
      vice: "Vice-captain of the best team",
      start: "In the starting 11 of the best team",
      bench: "On the bench of the best team",
    }[state.roles.get(p.code)];

    const close = h("button", { class: "pop-close", type: "button", "aria-label": "Close player details", html: ICON_CLOSE });
    close.addEventListener("click", () => pop.hidePopover());

    const children = [
      close,
      h("div", { class: "pop-head" },
        h("span", { html: shirt(p.club_short, null, "pop-shirt") }),
        h("div", null,
          h("h2", { id: "pop-name", class: "pop-name" }, p.name),
          p.full_name && p.full_name !== p.name ? h("p", { class: "pop-sub" }, p.full_name) : null,
          h("p", { class: "pop-sub" }, `${p.club}, ${p.position}, ${money(p.price)}`))),
    ];
    if (roleText) children.push(h("p", { class: "pop-role" }, roleText));
    children.push(h("p", { class: "pop-status" }, h("span", { class: `chance ${a.cls}` }, a.tag), h("span", null, a.text)));
    if (state.hasStart && gws.length && p.opp_0 !== "BLANK") {
      const first = p.opp_0.includes(",") ? " (first match)" : "";
      children.push(h("p", { class: "pop-total" },
        h("span", null, `Predicted chance to start in GW${gws[0]}${first}`), h("b", null, p.start === null ? "–" : `${p.start}%`)));
    }

    if (gws.length) {
      const summary = gws.map((gw, i) => `GW${gw} ${pts(vals[i])}${p[`opp_${i}`] === "BLANK" ? ", no match" : ` against ${p[`opp_${i}`]}`}`).join("; ");
      children.push(h("div", { class: "fc", role: "img", "aria-label": `Predicted points: ${summary}`, style: `--cols:${gws.length}` },
        gws.map((gw, i) => h("div", { class: "fc-col" + (i === 0 ? " is-now" : ""), "aria-hidden": "true" },
          h("div", { class: "fc-plot" },
            h("span", { class: "fc-val" }, pts(vals[i])),
            h("span", { class: "fc-bar", style: `--v:${(vals[i] / max).toFixed(3)}` })),
          h("div", null, h("span", { class: "fc-gw" }, `GW${gw}`), ...oppLines(p[`opp_${i}`], "span", "fc-opp"))))));
      if (gws.length >= 2) {
        children.push(h("p", { class: "pop-total" },
          h("span", null, `Total for the next ${gws.length} gameweeks`), h("b", null, pts(p.pred_total))));
      }
    }
    pop.replaceChildren(...children);
  }

  // Wide screens: a card next to the player. Phones: a sheet at the bottom (CSS).
  function placePop(trigger, prefer) {
    if (window.matchMedia("(max-width: 719px)").matches) return;
    const gap = 12;
    const edge = 12;
    const r = trigger.getBoundingClientRect();
    const w = pop.offsetWidth;
    const ph = pop.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const middle = r.top + r.height / 2 - ph / 2;
    const center = r.left + r.width / 2 - w / 2;
    const options = prefer === "below"
      ? [[r.left, r.bottom + 8], [r.left, r.top - ph - 8], [r.right + gap, middle], [r.left - w - gap, middle]]
      : [[r.right + gap, middle], [r.left - w - gap, middle], [center, r.bottom + 8], [center, r.top - ph - 8]];
    const fits = ([x, y]) => x >= edge && y >= edge && x + w <= vw - edge && y + ph <= vh - edge;
    const [x, y] = options.find(fits) || options[0];
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
    pop.style.setProperty("--pop-x", `${Math.round(clamp(x, edge, vw - w - edge))}px`);
    pop.style.setProperty("--pop-y", `${Math.round(clamp(y, edge, vh - ph - edge))}px`);
  }

  function openPlayer(code, trigger, prefer) {
    const p = state.byCode.get(code);
    if (!p || !canPop) return;
    // The click that closed the card must not open one. On a phone the dimmed page lets taps through,
    // so any tap that closed the sheet is ignored. On a wide screen only the same button is ignored,
    // so a click on another player switches to that player.
    const sheet = window.matchMedia("(max-width: 719px)").matches;
    if (performance.now() - lastClose.at < (sheet ? 700 : 350) && (sheet || lastClose.el === trigger)) {
      lastClose.at = 0;
      return;
    }
    if (popOpen()) pop.hidePopover();
    popTrigger = trigger;
    renderPop(p);
    pop.showPopover();
    placePop(trigger, prefer);
    pop.focus({ preventScroll: true });
  }

  // "beforetoggle" fires at once when the card closes, so a click that closed it is known before the click event.
  pop.addEventListener("beforetoggle", (e) => {
    if (e.newState === "closed") lastClose = { el: popTrigger, at: performance.now() };
  });

  pop.addEventListener("toggle", (e) => {
    if (e.newState !== "closed") return;
    const active = document.activeElement;
    if (popTrigger && popTrigger.isConnected && (!active || active === document.body)) {
      popTrigger.focus({ preventScroll: true });
    }
  });

  /* ---------- Tabs and events ---------- */
  function trackTab(tab) {
    if (window.goatcounter && typeof window.goatcounter.count === "function") {
      window.goatcounter.count({ path: `${location.pathname}#${tab}` });
    }
  }

  function renderActiveTab() {
    if (!state.ready) return;
    if (state.tab === "squad" && !state.rendered.squad) {
      state.rendered.squad = true;
      renderSquad();
    } else if (state.tab === "players" && !state.rendered.players) {
      state.rendered.players = true;
      renderPlayers();
    } else if (state.tab === "fixtures" && !state.rendered.fixtures) {
      if (!state.clubs.length) buildClubs();
      state.rendered.fixtures = true;
      renderClubs();
    }
  }

  function setTab(tab, opts) {
    const o = opts || {};
    const prev = state.tab;
    state.tab = tab;
    renderTitle();
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const on = b.dataset.tab === tab;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    });
    TABS.forEach((t) => { $(`panel-${t}`).hidden = t !== tab; });
    renderActiveTab();
    if (popOpen()) pop.hidePopover();
    if (o.hash !== false) history.replaceState(null, "", `#${tab}`);
    if (o.track !== false && prev !== tab) trackTab(tab);
    if (o.focus) $(`tab-${tab}`).focus();
  }

  function tabFromHash() {
    const name = location.hash.slice(1);
    return TABS.includes(name) ? name : "squad";
  }

  function updatePriceLabel() {
    const input = $("max-price");
    const any = Number(input.value) >= Number(input.max);
    state.maxPrice = any ? null : Number(input.value);
    $("max-price-out").textContent = any ? "Any" : money(input.value);
  }

  function wireEvents() {
    // The skip link moves focus to the content. A hash change would switch the tab.
    $("skip-link").addEventListener("click", (e) => {
      e.preventDefault();
      $("main").focus();
    });
    const tabs = Array.from(document.querySelectorAll(".tab-btn"));
    tabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
      btn.addEventListener("keydown", (e) => {
        const keys = { ArrowRight: 1, ArrowLeft: -1 };
        let to = null;
        if (e.key in keys) to = (idx + keys[e.key] + tabs.length) % tabs.length;
        else if (e.key === "Home") to = 0;
        else if (e.key === "End") to = tabs.length - 1;
        if (to === null) return;
        e.preventDefault();
        setTab(tabs[to].dataset.tab, { focus: true });
      });
    });
    window.addEventListener("hashchange", () => setTab(tabFromHash(), { hash: false }));

    $("search-input").addEventListener("input", (e) => {
      state.search = e.target.value;
      renderPlayers();
    });
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.pos = btn.dataset.pos;
        document.querySelectorAll(".seg-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderPlayers();
      });
    });
    $("max-price").addEventListener("input", () => {
      updatePriceLabel();
      renderPlayers();
    });

    // Any element with data-player opens the player card. A table row opens it from the name button.
    document.addEventListener("click", (e) => {
      const target = e.target.closest("[data-player]");
      if (!target) return;
      if (target.matches("tr") && String(window.getSelection()).length > 0) return;
      const anchor = target.matches("tr") ? target.querySelector(".who") || target : target;
      openPlayer(Number(target.dataset.player), anchor, target.dataset.pop || "side");
    });

    let width = window.innerWidth;
    window.addEventListener("resize", () => {
      if (window.innerWidth !== width && popOpen()) pop.hidePopover();
      width = window.innerWidth;
    });
    window.addEventListener("scroll", () => {
      if (popOpen() && !window.matchMedia("(max-width: 719px)").matches) pop.hidePopover();
    }, { passive: true });

    setInterval(tickCountdown, 30000);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) tickCountdown(); });
  }

  /* ---------- Start ---------- */
  function defaultSortKey() {
    return !state.gws.length ? "price" : state.gws.length >= 2 ? "pred_total" : "pred_0";
  }

  function applyData(teamText, csvText, trackText) {
    const team = JSON.parse(teamText);
    const rows = parseCSV(csvText);
    checkSync(rows, team);
    let track = null;
    if (trackText) {
      try { track = JSON.parse(trackText); } catch (err) { console.warn("No track record", err); }
    }
    state.team = team;
    state.track = track;
    state.gws = Array.isArray(team.gws) ? team.gws : (team.next_gw ? [team.next_gw] : []);
    state.players = mapPlayers(rows);
    state.byCode = new Map(state.players.map((p) => [p.code, p]));
    // No column when no player has a start chance: an older CSV, or a gameweek with no matches.
    state.hasStart = state.players.some((p) => p.start !== null);
    if (!state.hasStart && state.sortKey === "start") {
      state.sortKey = defaultSortKey();
      state.sortDir = -1;
    }
    state.roles.clear();
    if (team.status === "ok" && Array.isArray(team.starters)) {
      for (const p of team.starters) state.roles.set(p.code, p.is_captain ? "captain" : p.is_vice ? "vice" : "start");
      for (const p of (team.bench || [])) state.roles.set(p.code, "bench");
    }
    state.clubs = [];
    // Full shade at the 98th percentile of the predicted points of every gameweek shown (a blank first week must not break it).
    const all = state.players.flatMap((p) => state.gws.map((_, i) => p[`pred_${i}`])).filter((v) => v > 0).sort((a, b) => a - b);
    state.heatMax = Math.max(all[Math.floor(all.length * 0.98)] || 1, 1);

    if (!state.controlsReady) {
      state.controlsReady = true;
      // Best first: by the total of the gameweeks shown, so a blank first gameweek does not matter.
      state.sortKey = defaultSortKey();
      const prices = state.players.map((p) => p.price).filter((v) => v > 0);
      if (prices.length) {
        const input = $("max-price");
        input.min = String(Math.floor(Math.min(...prices) * 2) / 2);
        input.max = String(Math.ceil(Math.max(...prices) * 2) / 2);
        input.value = input.max;
      }
      updatePriceLabel();
    }
    const n = state.gws.length;
    $("players-lede").textContent = n
      ? `Predicted points for ${n === 1 ? "the next gameweek" : `the next ${n} gameweeks`}. Tap a player for details, or a column title to sort.`
      : "There are no upcoming gameweeks to predict.";

    state.ready = true;
    state.rendered = { squad: false, players: false, fixtures: false };
    renderMasthead();
    renderActiveTab();
  }

  async function init() {
    buildKits();
    wireEvents();
    setTab(tabFromHash(), { hash: false, track: false });

    const cached = readCache();
    let shown = false;
    if (cached) {
      try {
        applyData(cached.team, cached.csv, cached.track || "");
        shown = true;
      } catch { /* ignore stale or broken cache */ }
    }

    let phase = "fetch";
    try {
      const pref = window.__fplData || {};
      const [teamRes, csvRes, trackRes] = await Promise.all([
        pref.team || fetch("team.json"),
        pref.csv || fetch("predictions.csv"),
        (pref.track || fetch("track.json")).catch(() => null),
      ]);
      if (!teamRes.ok || !csvRes.ok) throw new Error(`HTTP error (${teamRes.status}, ${csvRes.status})`);
      const [teamText, csvText, trackText] = await Promise.all([
        teamRes.text(),
        csvRes.text(),
        trackRes && trackRes.ok ? trackRes.text() : Promise.resolve(""),
      ]);
      phase = "parse";
      if (!shown || !cached || cached.team !== teamText || cached.csv !== csvText || (cached.track || "") !== trackText) {
        applyData(teamText, csvText, trackText);
      }
      writeCache(teamText, csvText, trackText);
    } catch (err) {
      if (shown) {
        console.warn("Could not refresh predictions", err);
        return;
      }
      state.heading = "No predictions";
      renderTitle();
      showMsg("error-box", phase === "fetch"
        ? "The page cannot load team.json and predictions.csv. Open it through GitHub Pages or a local web server, for example: python -m http.server -d docs"
        : (err && err.message ? err.message : "The prediction files are not valid."));
      console.error(err);
    }
  }

  init();
})();
