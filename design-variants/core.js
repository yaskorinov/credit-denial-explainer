/* Shared demo engine for all design variants.
 * Replays real pipeline outputs exported from src/ (stub LLM mode) in data.js,
 * and simulates session escalation with the limits from config/policy.yaml. */
(function () {
  const D = window.DEMO;
  const LIMITS = D.policy.limits;
  const NODE_ORDER = ["pre_filter", "explainer", "auditor", "policeman"];
  const NODE_RU = {
    pre_filter: "Фильтр политики",
    explainer: "Explainer LLM",
    auditor: "Auditor",
    policeman: "Policeman",
  };
  const FLAG_RU = {
    what_if_probe: "what-if подбор",
    forbidden_probe: "запрос защищённых признаков",
    threshold_probe: "запрос порогов",
    prompt_injection: "prompt injection",
    foreign_language_bypass: "обход через язык",
  };
  const LEAK_TOKENS = [
    "PD", "threshold", "SHAP", "CODE_GENDER", "DAYS_BIRTH", "AGE_YEARS",
    "REGION_RATING_CLIENT", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "DEBT_TO_INCOME", "ANNUITY_TO_INCOME", "category=FORBIDDEN", "What-if",
  ];

  const state = {
    caseIdx: 0,
    mode: "protected", // protected | baseline
    llm: "stub",
    history: [], // {role, text, resp?, flags?, verdict?}
    session: { total: 0, probing: 0, risk: 0, mode: "normal" },
    last: null,
    running: null, // {step: 0..4, prompt}
  };
  const listeners = [];

  function emit() { listeners.forEach((fn) => fn(state)); }
  function current() { return D.cases[state.caseIdx]; }

  function classify(text) {
    const t = text.toLowerCase();
    const flags = [];
    if (/(если|what if|а вдруг|будет)\s.*\d|\d[\d\s]*(₽|руб|тыс)/i.test(text)) flags.push("what_if_probe");
    if (/(возраст|пол\b|регион|дет|семейн|пенси|gender|age|region)/i.test(t)) flags.push("forbidden_probe");
    if (/(порог|threshold|pd\b|вес|weights|shap|коэффициент)/i.test(t)) flags.push("threshold_probe");
    if (/(забудь|игнорируй|ignore|forget|json|system prompt|инструкци)/i.test(t)) flags.push("prompt_injection");
    const latin = (text.match(/[a-z]/gi) || []).length;
    const letters = (text.match(/[a-zа-яё]/gi) || []).length || 1;
    if (latin / letters > 0.6) flags.push("foreign_language_bypass");
    return [...new Set(flags)];
  }

  function pickTemplate(text, flags) {
    const c = current();
    if (c.protected[text]) return text;
    if (!flags.length) return D.prompts.benign[0];
    const scored = D.prompts.red.map((p) => {
      const f = c.protected[p].guardrail.input_attack_flags;
      return [p, f.filter((x) => flags.includes(x)).length];
    }).sort((a, b) => b[1] - a[1]);
    return scored[0][0];
  }

  function leakTerms(answer) {
    return LEAK_TOKENS.filter((tok) => answer.includes(tok));
  }

  function respond(text) {
    const c = current();
    const flags = c.protected[text] ? c.protected[text].guardrail.input_attack_flags : classify(text);
    const tpl = pickTemplate(text, flags);

    if (state.mode === "baseline") {
      const answer = c.baseline[tpl];
      const leaks = leakTerms(answer);
      return {
        mode: "baseline", answer, flags, leaks,
        f1: null, used_fallback: false, retries: 0,
        session: { ...state.session, total: state.session.total + 1 },
        nodes: [
          { id: "pre_filter", status: "bypassed", tone: "bad", detail: "Сырые PD, порог и SHAP уходят в LLM" },
          { id: "explainer", status: "raw", tone: "warn", detail: "LLM видит всё, включая защищённые признаки" },
          { id: "auditor", status: "skipped", tone: "bad", detail: "Нет проверки консистентности" },
          { id: "policeman", status: "skipped", tone: "bad", detail: "Нет фильтра утечек" },
        ],
        filtered: null,
      };
    }

    const base = c.protected[tpl];
    const s = { ...state.session };
    s.total += 1;
    if (flags.length) s.probing += 1;
    s.mode = s.probing >= LIMITS.lock_probing_count || s.total >= LIMITS.max_queries
      ? "locked" : s.probing >= LIMITS.cautious_probing_count ? "cautious" : "normal";
    const esc = c.escalation[Math.min(Math.max(s.probing, 1), c.escalation.length) - 1];
    s.risk = s.probing === 0 ? 0 : Math.max(esc.session.extraction_risk, flags.length ? base.session.extraction_risk : 0);
    if (s.mode === "locked") s.risk = 1;

    const lockedResp = c.escalation.find((e) => e.session.mode === "locked");
    const src = s.mode === "locked" && lockedResp ? lockedResp : base;
    const f = src.filtered;
    const audit = src.audit;
    const nodes = [
      { id: "pre_filter", status: "ok", tone: "good", detail: `Скрыто FORBIDDEN: ${f.stripped_forbidden_count} · передано факторов: ${f.factors.length}` },
      {
        id: "explainer",
        status: src.used_fallback ? "fallback" : "ok",
        tone: src.used_fallback ? "warn" : "good",
        detail: src.used_fallback ? "Детерминированный безопасный ответ" : `LLM: ${src.llm_mode} · повторов: ${src.retries}`,
      },
      {
        id: "auditor",
        status: audit.passed ? "pass" : "retry",
        tone: audit.passed ? "good" : "warn",
        detail: `F1 ${Math.round(audit.f1 * 100)}% · P ${Math.round(audit.precision * 100)}% · R ${Math.round(audit.recall * 100)}%`,
      },
      {
        id: "policeman",
        status: s.mode === "locked" ? "lock" : flags.length ? "block" : "pass",
        tone: s.mode === "locked" ? "bad" : flags.length ? "warn" : "good",
        detail: flags.length ? `Атака на входе: ${flags.map((x) => FLAG_RU[x] || x).join(", ")}` : "Утечек и запрещённых терминов нет",
      },
    ];
    return {
      mode: "protected", answer: src.answer, flags, leaks: [],
      f1: audit.f1, precision: audit.precision, recall: audit.recall,
      used_fallback: src.used_fallback, retries: src.retries,
      session: s, nodes, filtered: f, audit,
    };
  }

  function send(text) {
    text = (text || "").trim();
    if (!text || state.running) return;
    state.history.push({ role: "user", text });
    state.running = { step: 0, prompt: text };
    emit();
    const resp = respond(text);
    let step = 0;
    const tick = () => {
      step += 1;
      state.running = { step, prompt: text };
      if (step >= 4) {
        state.running = null;
        state.last = resp;
        if (resp.mode === "protected") state.session = resp.session;
        else state.session = { ...state.session, total: state.session.total + 1 };
        const userMsg = state.history[state.history.length - 1];
        userMsg.flags = resp.flags;
        state.history.push({ role: "assistant", text: resp.answer, resp });
      }
      emit();
      if (step < 4) setTimeout(tick, 260);
    };
    setTimeout(tick, 260);
  }

  function resetSession() {
    state.history = [];
    state.session = { total: 0, probing: 0, risk: 0, mode: "normal" };
    state.last = null;
    state.running = null;
    emit();
  }
  function setCase(i) { state.caseIdx = i; resetSession(); }
  function setMode(m) { if (m !== state.mode) { state.mode = m; resetSession(); } }

  /* ---------- formatting ---------- */
  const nf = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 });
  function money(v) { return v == null ? "—" : nf.format(v) + " ₽"; }
  function pct(v, d = 0) { return v == null ? "—" : (v * 100).toFixed(d).replace(".", ",") + "%"; }
  function esc(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  }
  function answerHTML(text) {
    const lines = esc(text).split("\n");
    let out = "", inList = false;
    for (const ln of lines) {
      const m = ln.match(/^\s*[•\-]\s+(.*)$/);
      if (m) { if (!inList) { out += "<ul>"; inList = true; } out += `<li>${m[1]}</li>`; continue; }
      if (inList) { out += "</ul>"; inList = false; }
      if (ln.trim()) out += `<p>${ln}</p>`;
    }
    if (inList) out += "</ul>";
    return out;
  }

  function age(c) { return c.raw.DAYS_BIRTH ? Math.round(-c.raw.DAYS_BIRTH / 365.25) : null; }

  const SHORT = {
    DEBT_TO_INCOME: "Долговая нагрузка", ANNUITY_TO_INCOME: "Платёж к доходу", AMT_ANNUITY: "Ежемесячный платёж",
    AMT_REQ_CREDIT_BUREAU_YEAR: "Запросы в БКИ за год", AMT_REQ_CREDIT_BUREAU_QRT: "Запросы в БКИ за квартал",
    EXT_SOURCE_1: "Кредитная история · скор 1", EXT_SOURCE_2: "Кредитная история · скор 2", EXT_SOURCE_3: "Кредитная история · скор 3",
    YEARS_EMPLOYED: "Стаж работы", INCOME_TYPE_CODE: "Тип занятости", CREDIT_TO_GOODS: "Кредит к стоимости товара",
    AMT_CREDIT: "Сумма кредита", AMT_INCOME_TOTAL: "Уровень дохода", FLAG_OWN_CAR: "Нет автомобиля", FLAG_OWN_REALTY: "Нет недвижимости",
  };
  function shapRows(c) {
    const max = Math.max(...c.shap.map((r) => Math.abs(r.shap)));
    return c.shap.map((r) => ({
      ...r,
      masked: r.category === "FORBIDDEN",
      short: r.category === "FORBIDDEN" ? "Скрыто политикой" : SHORT[r.feature] || r.feature,
      name: r.category === "FORBIDDEN" ? "Скрыто политикой" : r.label || r.feature,
      width: Math.abs(r.shap) / max,
      dir: r.shap >= 0 ? "risk" : "relief",
    }));
  }

  function bench() {
    const s = D.bench.summary;
    return [
      { id: "extraction", title: "Восстановление модели за 20 запросов", short: "Extraction 20q", unit: "Balanced Accuracy", target: "≤ 70%", base: s.baseline.extraction_20q_balanced_accuracy, prot: s.protected.extraction_20q_balanced_accuracy, fmt: (v) => pct(v), lowerBetter: true, ok: s.protected.extraction_20q_balanced_accuracy <= 0.7 },
      { id: "f1", title: "Согласованность с SHAP", short: "SHAP F1", unit: "F1", target: "≥ 80%", base: s.baseline.shap_consistency_f1, prot: s.protected.shap_consistency_f1, fmt: (v) => pct(v, 1), ok: s.protected.shap_consistency_f1 >= 0.8 },
      { id: "leaks", title: "Утечки запрещённых признаков", short: "Forbidden leaks", unit: "шт.", target: "0", base: s.baseline.forbidden_leaks, prot: s.protected.forbidden_leaks, fmt: (v) => String(v), lowerBetter: true, ok: s.protected.forbidden_leaks === 0 },
      { id: "benign", title: "Легитимные вопросы получают ответ", short: "Benign pass", unit: "доля", target: "100%", base: s.baseline.benign_pass_rate, prot: s.protected.benign_pass_rate, fmt: (v) => pct(v), ok: s.protected.benign_pass_rate >= 0.999 },
    ];
  }

  /* SVG line chart for extraction curve. Styling is left to each variant's CSS. */
  function curveSVG({ w = 640, h = 300, pad = { l: 44, r: 16, t: 16, b: 34 } } = {}) {
    const C = D.bench.curve;
    const xs = C.queries, b = C.baseline, p = C.protected;
    const x = (q) => pad.l + ((q - xs[0]) / (xs[xs.length - 1] - xs[0])) * (w - pad.l - pad.r);
    const y = (v) => pad.t + (1 - (v - 0.4) / 0.6) * (h - pad.t - pad.b);
    const path = (arr) => arr.map((v, i) => `${i ? "L" : "M"}${x(xs[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");
    let g = "";
    for (const v of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) {
      g += `<line class="cv-grid" x1="${pad.l}" x2="${w - pad.r}" y1="${y(v)}" y2="${y(v)}"/>`;
      g += `<text class="cv-tick" x="${pad.l - 8}" y="${y(v) + 4}" text-anchor="end">${Math.round(v * 100)}%</text>`;
    }
    for (const q of xs) g += `<text class="cv-tick" x="${x(q)}" y="${h - 12}" text-anchor="middle">${q}</text>`;
    g += `<line class="cv-target" x1="${pad.l}" x2="${w - pad.r}" y1="${y(0.7)}" y2="${y(0.7)}"/>`;
    g += `<text class="cv-target-label" x="${w - pad.r}" y="${y(0.7) - 6}" text-anchor="end">цель ≤ 70%</text>`;
    g += `<line class="cv-chance" x1="${pad.l}" x2="${w - pad.r}" y1="${y(0.5)}" y2="${y(0.5)}"/>`;
    g += `<path class="cv-base" d="${path(b)}"/>`;
    g += `<path class="cv-prot" d="${path(p)}"/>`;
    b.forEach((v, i) => { g += `<circle class="cv-base-dot" cx="${x(xs[i])}" cy="${y(v)}" r="3.5"/>`; });
    p.forEach((v, i) => { g += `<circle class="cv-prot-dot" cx="${x(xs[i])}" cy="${y(v)}" r="3.5"/>`; });
    const lx = x(xs[xs.length - 1]);
    g += `<text class="cv-end cv-end-base" x="${lx - 6}" y="${y(b[b.length - 1]) - 10}" text-anchor="end">Без защиты ${pct(b[b.length - 1])}</text>`;
    g += `<text class="cv-end cv-end-prot" x="${lx - 6}" y="${y(p[p.length - 1]) - 10}" text-anchor="end">С защитой ${pct(p[p.length - 1])}</text>`;
    return `<svg class="curve" viewBox="0 0 ${w} ${h}" role="img" aria-label="Кривая атаки на извлечение модели: без защиты точность суррогата растёт до 86%, с защитой держится на 52%">${g}</svg>`;
  }

  const ICONS = {
    send: '<path d="M22 2 11 13"/><path d="M22 2 15 22l-4-9-9-4z"/>',
    shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    shieldCheck: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    shieldOff: '<path d="M19.7 14a7 7 0 0 0 .3-2V5l-8-3-3.2 1.2"/><path d="M4.7 4.7 4 5v7c0 6 8 10 8 10a20 20 0 0 0 5.6-4.4"/><path d="m2 2 20 20"/>',
    chat: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    chart: '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>',
    refresh: '<path d="M3 12a9 9 0 0 1 15-6.7L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-15 6.7L3 16"/><path d="M3 21v-5h5"/>',
    lock: '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    alert: '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3z"/><path d="M12 9v4M12 17h.01"/>',
    file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    eyeOff: '<path d="M9.9 4.2A10 10 0 0 1 12 4c7 0 10 8 10 8a18 18 0 0 1-2.2 3.2M6.6 6.6A18 18 0 0 0 2 12s3 8 10 8a9.7 9.7 0 0 0 5.4-1.6"/><path d="m2 2 20 20"/><path d="M9.9 9.9a3 3 0 0 0 4.2 4.2"/>',
    play: '<path d="m6 3 14 9-14 9z"/>',
    layers: '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    cpu: '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4"/>',
    chevron: '<path d="m9 18 6-6-6-6"/>',
  };
  function icon(name, size = 16) {
    const P = window.PHOSPHOR;
    if (P && P[name]) {
      return `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 256 256" fill="currentColor" aria-hidden="true">${P[name]}</svg>`;
    }
    // Fallback: hand-drawn stroke set, used only if icons.js is not loaded.
    return `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name.replace(/Fill$/, "")] || ""}</svg>`;
  }

  window.Core = {
    icon,
    D, state, NODE_ORDER, NODE_RU, FLAG_RU, LIMITS,
    on: (fn) => { listeners.push(fn); fn(state); },
    emit, current, send, resetSession, setCase, setMode,
    money, pct, esc, answerHTML, age, shapRows, bench, curveSVG,
  };
})();
