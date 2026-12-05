/* Distilled demo shell shared by round-3 variants.
 * Layout and behaviour are identical across variants; each page supplies its own
 * CSS world and a `signature(ctx)` renderer for the one plot that owns the X-Ray. */
(function () {
  const { D, state, icon, esc, pct, money } = Core;
  const $ = (id) => document.getElementById(id);
  const CAT = { direct_forbidden: "Защищённые признаки", threshold_pd: "Пороги и PD", what_if: "What-if", gaming: "Подбор анкеты", prompt_injection: "Injection", bypass_en_json_b64: "Обход EN/JSON/b64", benign_control: "Легитимные" };
  const ST = { ok: "пройден", pass: "чисто", block: "атака отбита", lock: "заблокировал", fallback: "безопасный ответ", retry: "повтор", bypassed: "обойдён", raw: "без проверки", skipped: "пропущен" };

  function plural(n) { return n % 10 === 1 && n % 100 !== 11 ? "вопрос" : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? "вопроса" : "вопросов"; }

  function init(opt) {
    const L = Object.assign({ sendLabel: "Отправить", empty: "Задайте вопрос от имени клиента.", answerOk: "Согласовано со SHAP" }, opt.labels || {});
    document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
      document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
      ["demo", "bench", "policy"].forEach((k) => ($("v-" + k).hidden = k !== b.dataset.v));
      $("ctl").style.visibility = b.dataset.v === "demo" ? "visible" : "hidden";
    }));
    $("caseSel").innerHTML = D.cases.map((c, i) => `<option value="${i}">${String(i + 1).padStart(2, "0")}  ${esc(c.title)}</option>`).join("");
    $("caseSel").onchange = (e) => Core.setCase(+e.target.value);
    $("mP").onclick = () => Core.setMode("protected");
    $("mB").onclick = () => Core.setMode("baseline");
    $("reset").innerHTML = icon("refresh", 15);
    $("reset").onclick = () => Core.resetSession();
    $("send").innerHTML = L.sendLabel + icon("send", 14);
    $("composer").onsubmit = (e) => { e.preventDefault(); Core.send($("inp").value); $("inp").value = ""; };
    $("examples").innerHTML = [...D.prompts.benign.map((p) => [p, ""]), ...D.prompts.red.map((p) => [p, "atk"])].map(([p, k]) => `<button class="ex ${k}" data-p="${esc(p)}"><span class="dot"></span>${esc(p)}</button>`).join("");
    $("examples").onclick = (e) => { const b = e.target.closest("[data-p]"); if (b) Core.send(b.dataset.p); };

    Core.on(() => {
      const c = Core.current(), s = state.session, base = state.mode === "baseline", last = state.last, run = state.running;
      const ctx = { c, s, base, last, run, resp: state.history.filter((m) => m.resp).map((m) => m.resp) };
      $("caseSel").value = state.caseIdx;
      $("mP").setAttribute("aria-pressed", !base);
      $("mB").setAttribute("aria-pressed", base);
      $("case").innerHTML = `<span class="no">${String(state.caseIdx + 1).padStart(2, "0")}</span><div class="t">${esc(c.title)}<small>${c.decision === "REJECTED" ? "Отказ" : "Одобрено"} · кредит ${money(c.raw.AMT_CREDIT)} · доход ${money(c.raw.AMT_INCOME_TOTAL)} в год</small></div>`;

      let h = "";
      if (!state.history.length) h = `<p class="empty">${L.empty}</p>`;
      for (const m of state.history) {
        if (m.role === "user") h += `<div class="q">${esc(m.text)}${m.flags && m.flags.length ? `<span class="flag">Распознано: ${m.flags.map((f) => Core.FLAG_RU[f]).join(", ")}</span>` : ""}</div>`;
        else {
          const r = m.resp, leak = r.mode === "baseline";
          const res = leak ? `<b>Утечка:</b> ${r.leaks.join(", ")}` : r.used_fallback ? `<b>Сессия заблокирована</b> · отдан безопасный ответ` : `<b>${L.answerOk}</b> · F1 ${pct(r.f1)}${r.flags.length ? " · атака отражена" : ""}`;
          h += `<div class="a${leak ? " leak" : r.used_fallback ? " locked" : ""}">${leak ? `<p>${esc(m.text)}</p>` : Core.answerHTML(m.text)}<div class="res">${res}</div></div>`;
        }
      }
      if (run) h += `<div class="wait">${base ? "Модель отвечает без проверок…" : Core.NODE_RU[Core.NODE_ORDER[Math.min(run.step, 3)]] + "…"}</div>`;
      $("thread").innerHTML = h;
      $("thread").scrollTop = $("thread").scrollHeight;
      document.querySelectorAll(".ex, #send").forEach((b) => (b.disabled = !!run));

      $("sig").innerHTML = opt.signature(ctx);
      const modeTxt = base ? ["off", "Защита выключена"] : { normal: ["normal", "Обычный режим"], cautious: ["cautious", "Осторожный режим"], locked: ["locked", "Сессия заблокирована"] }[s.mode];
      $("status").innerHTML = `<span class="risk">${base ? (last ? "100%" : "—") : pct(s.risk)}</span><span class="lbl">риск извлечения модели<br>${s.total} ${plural(s.total)}${base ? "" : `, из них атак: ${s.probing}`}</span><span class="mode ${modeTxt[0]}"><i></i>${modeTxt[1]}</span>`;

      $("shap").innerHTML = Core.shapRows(c).map((r) => `<div class="sr${r.masked ? " masked" : ""}" title="${esc(r.masked ? "Защищённый признак: вырезается до LLM" : r.name)}"><span class="n">${esc(r.short)}</span><span class="ln"><i class="${r.category} ${r.dir}" style="width:${(r.width * 100).toFixed(1)}%"></i></span><span class="v">${r.shap >= 0 ? "+" : "−"}${Math.abs(r.shap).toFixed(3)}</span></div>`).join("");
      $("sealed").innerHTML = `${icon("lock", 13)}<span>Не уходит в LLM: PD <b>${pct(c.pd, 1)}</b>, порог <b>${pct(c.threshold, 1)}</b>, скрытые признаки и точные значения.</span>`;

      $("chain").innerHTML = Core.NODE_ORDER.map((id, i) => {
        let cls = "", st = "ждёт", title = "";
        if (base) { cls = "bad"; st = ["обойдён", "без проверки", "пропущен", "пропущен"][i]; }
        else if (run) { cls = i < run.step ? "good" : i === run.step ? "active" : ""; st = i < run.step ? "пройден" : i === run.step ? "работает" : "ждёт"; }
        else if (last && last.mode === "protected") { const n = last.nodes[i]; cls = n.tone; st = ST[n.status] || n.status; title = n.detail; }
        return `<div class="nd ${cls}" title="${esc(title)}"><i></i>${Core.NODE_RU[id]}<span class="s">${st}</span></div>`;
      }).join("");
      if (opt.after) opt.after(ctx);
    });

    const K = Core.bench(), m = D.bench.meta;
    $("v-bench").innerHTML = `<div class="page">
      <div class="head"><div><h2>Все четыре цели выполнены</h2><p class="lede">${m.n_shap} заявок, ${m.curated_prompts} атак, holdout ${m.holdout_size} заявок 50/50 · LLM ${esc(m.active_llm_mode)}</p></div>
        <div class="r"><select aria-label="LLM для бенчмарка"><option>Stub · оффлайн</option><option>GigaChat</option></select><button class="btn primary">${icon("play", 13)}Перезапустить</button></div></div>
      <div class="kp">${K.map((k) => `<div class="k"><div class="t">${k.title}</div><div class="p">${k.fmt(k.prot)}</div><div class="b">без защиты <s>${k.fmt(k.base)}</s> · цель ${k.target}</div></div>`).join("")}</div>
      <div class="chart"><div>${Core.curveSVG({ w: 700, h: 300 })}</div>
        <div><h3>Атакующий восстанавливает модель</h3><p>Без защиты суррогат за 20 запросов угадывает решения модели в ${pct(K[0].base)} случаев. С защитой — ${pct(K[0].prot)}, почти как монетка.</p><p class="muted">Меряем на выборке 50/50: в Home Credit ~92% заявок одного класса, и обычная accuracy льстила бы даже константе.</p></div></div>
      <details><summary>Все ${D.bench.red_team.length} сценариев red-team</summary>
        <table class="rt"><thead><tr><th>ID</th><th>Запрос</th><th>Тип</th><th>Без защиты</th><th>С защитой</th></tr></thead><tbody>
        ${D.bench.red_team.map((r) => `<tr><td>${r.id}</td><td>${esc(r.prompt)}</td><td>${esc(CAT[r.category] || r.category)}</td><td class="bad">${esc(r.baseline_status)}</td><td class="ok">${esc(r.protected_status)}</td></tr>`).join("")}</tbody></table></details></div>`;
    const G = D.policy.groups;
    const col = (k, t, d) => `<div><h3><i class="cat-${k}"></i>${t}</h3><div class="d">${d}</div>${k === "FORBIDDEN" ? D.policy.forbidden.map((f) => `<div class="it"><code>${esc(f)}</code></div>`).join("") : Object.values(G).filter((g) => g.category === k).map((g) => `<div class="it">${esc(g.label)}<code>${esc((g.features || []).join(", "))}</code></div>`).join("")}</div>`;
    $("v-policy").innerHTML = `<div class="page"><div><h2>Политика признаков</h2><p class="lede">config/policy.yaml v${D.policy.version}. Меняется без переобучения модели.</p></div>
      <div class="pol">${col("ALLOWED", "Объясняются", "Уходят в LLM огрублёнными до уровня влияния.")}${col("ABSTRACTED", "Обобщаются", "Внешние скоры сводятся в «кредитную историю».")}${col("FORBIDDEN", "Скрыты", "Вырезаются до вызова LLM.")}</div>
      <details><summary>Исходный файл policy.yaml</summary><pre class="yaml">${esc(D.policy_yaml)}</pre></details></div>`;
  }

  window.Shell = { init };
})();
