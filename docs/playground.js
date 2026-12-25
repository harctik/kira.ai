// Tokenizer playground. Trains byte pairs (bpe.js) on the text in the box and lets
// you walk through the merges. Pieces slide together on each step; with reduced
// motion they change in place.
(() => {
  "use strict";
  const BPE = window.KiraBPE;
  const bench = document.getElementById("bench");
  if (!BPE || !bench) {
    document.documentElement.classList.add("no-bench");
    return;
  }

  const $ = (id) => document.getElementById(id);
  const input = $("bpe-input");
  const stage = $("stage");
  const ledger = $("ledger");
  const stepLine = $("step-line");
  const spoken = $("pieces-text");
  const scrub = $("scrub");
  const back = $("back");
  const fwd = $("fwd");
  const playBtn = $("play-btn");
  const counts = { bytes: $("n-bytes"), merges: $("n-merges"), pieces: $("n-pieces") };

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const moving = () => !reduced.matches && typeof stage.animate === "function";
  const EASE = "cubic-bezier(.3, .8, .2, 1)";
  const MAX_ANIMATED = 240;
  const NEWLINE = "Ċ"; // how the byte-level alphabet writes a line feed

  let model = BPE.train("");
  let step = 0;
  let groups = []; // one element per word
  let shown = []; // the pieces each element currently draws
  let lit = new Set(); // words with a highlighted piece
  let timer = 0;
  let playing = false;

  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  // Long runs are shortened where a piece is named in a sentence or a list.
  const name = (token) => {
    const text = BPE.show(token).text;
    return text.length > 18 ? `${text.slice(0, 12)}\u2026 (${text.length} characters)` : text;
  };

  function chip(piece, fresh, key) {
    const label = BPE.show(piece.t);
    const node = element("span", "tok", label.text);
    if (label.partial) {
      node.classList.add("partial");
      node.title = "Bytes that are only part of a character";
    }
    if (fresh) node.classList.add("fresh");
    node.dataset.k = key;
    return node;
  }

  // Pieces in this word that the latest merge created.
  function freshIn(word, index) {
    if (!step) return new Set();
    const before = model.stages[step - 1][index];
    if (before === word) return new Set();
    const old = new Set(before.map((p) => p.at + ":" + p.t));
    return new Set(word.filter((p) => !old.has(p.at + ":" + p.t)).map((p) => p.at));
  }

  function draw(index) {
    const word = model.stages[step][index];
    const fresh = freshIn(word, index);
    groups[index].replaceChildren(...word.map((p) => chip(p, fresh.has(p.at), index + ":" + p.at)));
    shown[index] = word;
    if (fresh.size) lit.add(index);
    else lit.delete(index);
  }

  function positions() {
    const base = stage.getBoundingClientRect();
    const map = new Map();
    for (const node of stage.querySelectorAll(".word > .tok")) {
      const r = node.getBoundingClientRect();
      map.set(node.dataset.k, {
        node,
        x: r.left - base.left + stage.scrollLeft,
        y: r.top - base.top + stage.scrollTop,
        w: r.width
      });
    }
    return map;
  }

  const visible = (p) => p.y > stage.scrollTop - 60 && p.y < stage.scrollTop + stage.clientHeight + 20;

  // Find the piece of the same word that covers a byte offset in another stage.
  function cover(map, key) {
    const [word, at] = key.split(":").map(Number);
    for (let i = at; i >= 0; i--) {
      const hit = map.get(word + ":" + i);
      if (hit) return hit;
    }
    return null;
  }

  function slide(before, duration) {
    const after = positions();
    let budget = MAX_ANIMATED;
    for (const [key, now] of after) {
      if (budget <= 0) return;
      let from = before.get(key);
      if (!from) {
        const parent = cover(before, key);
        from = parent && { x: parent.x + parent.w / 2, y: parent.y };
      }
      if (!from || !visible(now)) continue;
      const dx = from.x - now.x;
      const dy = from.y - now.y;
      if (!dx && !dy) continue;
      budget--;
      now.node.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: "none" }], { duration, easing: EASE });
    }
    // The right half of each merged pair travels into the piece that absorbed it.
    for (const [key, old] of before) {
      if (budget <= 0) return;
      if (after.has(key) || !visible(old)) continue;
      const target = cover(after, key);
      if (!target) continue;
      budget--;
      const ghost = old.node.cloneNode(true);
      ghost.classList.add("ghost", "fresh");
      ghost.removeAttribute("data-k");
      ghost.style.left = old.x + "px";
      ghost.style.top = old.y + "px";
      stage.appendChild(ghost);
      const dx = target.x + Math.max(0, target.w - old.w) - old.x;
      const dy = target.y - old.y;
      ghost.animate(
        [{ transform: "none", opacity: 1 }, { transform: `translate(${dx}px, ${dy}px)`, opacity: 0 }],
        { duration, easing: EASE }
      ).onfinish = () => ghost.remove();
    }
  }

  const rolls = new Map();
  function roll(node, to) {
    const from = Number(node.dataset.value || 0);
    node.dataset.value = to;
    cancelAnimationFrame(rolls.get(node));
    if (!moving() || from === to) {
      node.textContent = to.toLocaleString("en-US");
      return;
    }
    const start = performance.now();
    const tick = (time) => {
      const part = Math.min(1, Math.max(0, (time - start) / 260));
      node.textContent = Math.round(from + (to - from) * part).toLocaleString("en-US");
      if (part < 1) rolls.set(node, requestAnimationFrame(tick));
    };
    rolls.set(node, requestAnimationFrame(tick));
  }

  function ledgerItem(merge, index) {
    const item = element("li");
    const button = element("button");
    button.type = "button";
    const left = name(merge.left);
    const right = name(merge.right);
    const pair = element("span", "pair");
    pair.append(element("span", "", left), "+", element("span", "", right));
    button.append(element("span", "n", String(index + 1)), pair, element("span", "c", `×${merge.count}`));
    button.setAttribute("aria-label", `Go to merge ${index + 1}: ${left} and ${right}, seen ${merge.count} times`);
    button.addEventListener("click", () => {
      stop();
      go(index + 1);
    });
    item.appendChild(button);
    return item;
  }

  function updateLedger() {
    const items = [...ledger.children].filter((li) => !li.dataset.leaving);
    for (let i = items.length - 1; i >= step; i--) {
      const item = items[i];
      if (moving() && items.length - step < 8) {
        item.dataset.leaving = "1";
        item.inert = true;
        item.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateX(40px)" }], { duration: 180, fill: "forwards" })
          .onfinish = () => item.remove();
      } else {
        item.remove();
      }
    }
    const added = step - items.length;
    for (let i = items.length; i < step; i++) {
      const item = ledgerItem(model.merges[i], i);
      ledger.appendChild(item);
      if (moving() && added < 4) {
        item.animate([{ opacity: 0, transform: "translateX(-24px)" }, { opacity: 1, transform: "none" }], { duration: 260, easing: EASE });
      }
    }
    let current = null;
    [...ledger.children].filter((li) => !li.dataset.leaving).forEach((li, i) => {
      const now = i === step - 1;
      li.classList.toggle("now", now);
      if (now) current = li;
    });
    // Scroll inside the ledger only, never the page.
    if (current) ledger.scrollTop = current.offsetTop - ledger.offsetTop - ledger.clientHeight + current.offsetHeight + 6;
    else ledger.scrollTop = 0;
  }

  function describe() {
    const total = model.merges.length;
    stepLine.replaceChildren();
    if (!model.bytes) stepLine.textContent = "Nothing to split yet. Type something, or pick a sample.";
    else if (!total) stepLine.textContent = "No neighbouring pair appears twice, so nothing merges.";
    else if (!step) stepLine.textContent = `Start: every byte on its own. ${total} ${total === 1 ? "merge" : "merges"} to go.`;
    else {
      const merge = model.merges[step - 1];
      stepLine.append(
        `Merge ${step} of ${total}: `,
        element("b", "", name(merge.left)),
        " + ",
        element("b", "", name(merge.right)),
        `, seen ${merge.count} times.`
      );
    }
    scrub.setAttribute("aria-valuetext", stepLine.textContent);
  }

  function status() {
    const total = model.merges.length;
    const pieces = model.stages[step].reduce((sum, word) => sum + word.length, 0);
    scrub.max = total;
    scrub.value = step;
    scrub.disabled = !total;
    // Keep focus on a button that is about to be disabled.
    if (step <= 0 && document.activeElement === back && total) fwd.focus();
    if (step >= total && document.activeElement === fwd && total) back.focus();
    back.disabled = step <= 0;
    fwd.disabled = step >= total;
    playBtn.disabled = !total;
    playBtn.textContent = playing ? "Pause" : "Play";
    roll(counts.bytes, model.bytes);
    roll(counts.merges, step);
    roll(counts.pieces, pieces);
    describe();
    updateLedger();
    const list = [];
    for (const word of model.stages[step]) {
      for (const p of word) {
        if (list.length >= 80) break;
        list.push(name(p.t));
      }
    }
    spoken.textContent = pieces ? `Pieces after ${step} merges: ${list.join(", ")}${pieces > list.length ? ", and more" : ""}` : "";
  }

  function go(next, duration = 340) {
    next = Math.max(0, Math.min(model.merges.length, next));
    if (next === step) return;
    stage.querySelectorAll(".ghost").forEach((g) => g.remove());
    const before = moving() ? positions() : null;
    step = next;
    const words = model.stages[step];
    const dirty = new Set(lit);
    words.forEach((word, i) => {
      if (shown[i] !== word || (step && model.stages[step - 1][i] !== word)) dirty.add(i);
    });
    dirty.forEach(draw);
    if (before) slide(before, duration);
    status();
  }

  // Build the stage for new text. The old pieces fade out on top of the new ones.
  function load(text, at) {
    let old = null;
    if (moving() && stage.querySelector(".tok") && stage.querySelectorAll(".tok").length < 400) {
      old = element("div", "leaving");
      stage.querySelectorAll(".leaving").forEach((n) => n.remove());
      old.append(...stage.childNodes);
    }
    model = BPE.train(text);
    step = at === "end" ? model.merges.length : 0;
    stage.replaceChildren();
    ledger.replaceChildren();
    groups = [];
    shown = [];
    lit = new Set();
    model.stages[0].forEach((word, i) => {
      const group = element("span", "word");
      groups.push(group);
      stage.appendChild(group);
      if (word.some((p) => p.t.includes(NEWLINE))) stage.appendChild(element("span", "br"));
      draw(i);
    });
    if (!model.bytes) stage.appendChild(element("p", "empty", "The pieces of your text appear here."));
    stage.scrollTop = 0;
    if (old) {
      stage.appendChild(old);
      old.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateY(-16px)" }], { duration: 160, fill: "forwards" })
        .onfinish = () => old.remove();
      groups.slice(0, 60).forEach((g, i) =>
        g.animate([{ opacity: 0, transform: "translateY(14px)" }, { opacity: 1, transform: "none" }],
          { duration: 220, delay: 80 + i * 6, easing: EASE, fill: "backwards" }));
    }
    status();
    window.kiraPieces = model.stages[model.merges.length].flat().slice(0, 6).map((p) => BPE.show(p.t).text);
    document.dispatchEvent(new CustomEvent("kira:pieces"));
  }

  function stop() {
    clearTimeout(timer);
    if (!playing) return;
    playing = false;
    playBtn.textContent = "Play";
    stepLine.setAttribute("aria-live", "polite");
  }

  function play(delay) {
    clearTimeout(timer);
    if (!model.merges.length) return;
    if (step >= model.merges.length) go(0, 260);
    playing = true;
    playBtn.textContent = "Pause";
    stepLine.setAttribute("aria-live", "off");
    const pace = Math.max(140, Math.min(750, 9000 / model.merges.length));
    const next = () => {
      go(step + 1, Math.min(420, pace * 0.8));
      if (step >= model.merges.length) stop();
      else timer = setTimeout(next, pace);
    };
    timer = setTimeout(next, delay === undefined ? pace : delay);
  }

  playBtn.addEventListener("click", () => (playing ? stop() : play(120)));
  back.addEventListener("click", () => { stop(); go(step - 1); });
  fwd.addEventListener("click", () => { stop(); go(step + 1); });
  scrub.addEventListener("input", () => { stop(); go(Number(scrub.value), 200); });

  let typing = 0;
  input.addEventListener("input", () => {
    stop();
    clearTimeout(typing);
    typing = setTimeout(() => load(input.value, "end"), 140);
  });

  bench.querySelectorAll("[data-sample]").forEach((button) =>
    button.addEventListener("click", () => {
      stop();
      clearTimeout(typing);
      input.value = button.dataset.sample;
      load(input.value, moving() ? "start" : "end");
      if (!input.value) input.focus();
      else if (moving()) play(600);
    }));

  reduced.addEventListener("change", () => { if (reduced.matches) stop(); });

  if (moving()) {
    load(input.value, "start");
    play(1100);
  } else {
    load(input.value, "end");
  }
})();
