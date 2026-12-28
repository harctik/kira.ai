// Menu, section transitions, the model diagram, preset squares, the timing bars,
// the data flow and the copy button. The page is complete without this file, and
// nothing moves when reduced motion is asked for.
(() => {
  "use strict";
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const moving = () => !reduced.matches && typeof document.body.animate === "function";
  const canWatch = "IntersectionObserver" in window;
  const EASE = "cubic-bezier(.2, .8, .2, 1)";
  const all = (selector, root = document) => [...root.querySelectorAll(selector)];

  function whenSeen(element, run, threshold = 0.2) {
    if (!canWatch) return run();
    const watcher = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        watcher.disconnect();
        run();
      }
    }, { threshold });
    watcher.observe(element);
  }
  const below = (element) => element.getBoundingClientRect().top > window.innerHeight;

  // Mobile menu
  const menuButton = document.getElementById("menu-btn");
  const nav = document.getElementById("nav");
  const isOpen = () => menuButton.getAttribute("aria-expanded") === "true";
  function setMenu(open) {
    if (open === isOpen()) return;
    menuButton.setAttribute("aria-expanded", String(open));
    menuButton.textContent = open ? "Close" : "Menu";
    nav.getAnimations?.().forEach((a) => a.cancel());
    if (open) {
      nav.classList.remove("closing");
      nav.classList.add("open");
      return;
    }
    const done = () => { if (!isOpen()) nav.classList.remove("open", "closing"); };
    if (!moving() || !window.matchMedia("(max-width: 860px)").matches) return done();
    nav.classList.add("closing");
    setTimeout(done, 170);
  }
  menuButton.addEventListener("click", () => setMenu(!isOpen()));
  nav.addEventListener("click", (event) => { if (event.target.closest("a")) setMenu(false); });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && isOpen()) {
      setMenu(false);
      menuButton.focus();
    }
  });
  document.addEventListener("pointerdown", (event) => {
    if (isOpen() && !event.target.closest("header")) setMenu(false);
  });
  document.addEventListener("focusin", (event) => {
    if (isOpen() && !event.target.closest("header")) setMenu(false);
  });

  // In-page links: the old view leaves and the new one arrives, where supported.
  document.addEventListener("click", (event) => {
    const link = event.target.closest('a[href^="#"]');
    if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey) return;
    const target = document.getElementById(link.getAttribute("href").slice(1));
    if (!target || !document.startViewTransition || !moving()) return;
    event.preventDefault();
    const transition = document.startViewTransition(() => {
      if (!isOpen()) nav.classList.remove("open", "closing");
      history.pushState(null, "", "#" + target.id);
      target.scrollIntoView({ behavior: "instant", block: "start" });
      target.tabIndex = -1;
      target.focus({ preventScroll: true });
    });
    transition.ready.catch(() => {});
    transition.finished.catch(() => {});
  });

  // Current section in the navigation
  if (canWatch) {
    const links = new Map(all('a[href^="#"]', nav).map((a) => [a.getAttribute("href").slice(1), a]));
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        const link = links.get(entry.target.id);
        if (!link) return;
        if (entry.isIntersecting) link.setAttribute("aria-current", "true");
        else link.removeAttribute("aria-current");
      });
    }, { rootMargin: "-35% 0px -64% 0px" });
    links.forEach((_, id) => { const section = document.getElementById(id); if (section) spy.observe(section); });
  }

  // Model diagram: morph between the two files.
  const arch = document.querySelector(".arch");
  const archMain = document.querySelector(".arch-main");
  arch.dataset.mode = "gpt";
  const rendered = (element) => element.getClientRects().length > 0;

  function setMode(mode) {
    if (mode === arch.dataset.mode) return;
    all(".ghost", archMain).forEach((g) => g.remove());
    const nodes = all(".node", archMain);
    const animate = moving();
    const base = () => archMain.getBoundingClientRect();
    const before = new Map();
    if (animate) {
      const b = base();
      nodes.filter(rendered).forEach((n) => {
        const r = n.getBoundingClientRect();
        before.set(n, { x: r.left - b.left, y: r.top - b.top });
      });
      // Parts that only the current file has drift out.
      all("[data-only]", archMain).filter(rendered).forEach((part) => {
        const r = part.getBoundingClientRect();
        const ghost = part.cloneNode(true);
        ghost.removeAttribute("data-only");
        ghost.removeAttribute("data-k");
        ghost.classList.add("ghost");
        ghost.setAttribute("aria-hidden", "true");
        Object.assign(ghost.style, { left: r.left - b.left + "px", top: r.top - b.top + "px", width: r.width + "px" });
        archMain.appendChild(ghost);
        ghost.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateX(60px)" }], { duration: 260, easing: "ease-in", fill: "forwards" })
          .onfinish = () => ghost.remove();
      });
    }
    arch.dataset.mode = mode;
    all("[data-model]", arch).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.model === mode)));
    if (!animate) return;
    const b = base();
    before.forEach((from, node) => {
      if (!rendered(node) || node.classList.contains("ghost")) return;
      const r = node.getBoundingClientRect();
      const dx = from.x - (r.left - b.left);
      const dy = from.y - (r.top - b.top);
      if (dx || dy) node.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: "none" }], { duration: 420, easing: EASE });
    });
    all(`[data-only="${mode}"], [data-about="${mode}"]`, arch).filter(rendered).forEach((part, i) => {
      part.animate([{ opacity: 0, transform: "translateX(-28px)" }, { opacity: 1, transform: "none" }],
        { duration: 340, delay: 120 + i * 45, easing: EASE, fill: "backwards" });
    });
  }
  all("[data-model]", arch).forEach((b) => b.addEventListener("click", () => setMode(b.dataset.model)));

  // Causal attention over the first pieces from the playground.
  const attend = document.createElement("div");
  attend.className = "attend";
  const hint = document.createElement("p");
  hint.className = "small";
  hint.textContent = "Attention is causal. Pick a piece to see which positions it can read: itself and earlier ones.";
  const row = document.createElement("div");
  row.className = "attend-row";
  row.setAttribute("role", "group");
  row.setAttribute("aria-label", "Pick a position");
  const arcs = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  arcs.setAttribute("aria-hidden", "true");
  attend.append(hint, row);
  archMain.insertBefore(attend, document.getElementById("net"));
  let chosen = 0;

  function drawArcs() {
    const buttons = all("button", row);
    arcs.replaceChildren();
    const box = row.getBoundingClientRect();
    const centre = (i) => {
      const r = buttons[i].getBoundingClientRect();
      return r.left + r.width / 2 - box.left;
    };
    buttons.forEach((button, i) => {
      button.setAttribute("aria-pressed", String(i === chosen));
      button.classList.toggle("read", i < chosen);
      button.classList.toggle("later", i > chosen);
    });
    for (let i = 0; i < chosen; i++) {
      const from = centre(chosen);
      const to = centre(i);
      const lift = Math.max(4, 54 - (chosen - i) * 13);
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M${from} 56C${from} ${lift} ${to} ${lift} ${to} 56`);
      path.setAttribute("pathLength", "1");
      arcs.appendChild(path);
    }
  }

  function fillAttention() {
    const pieces = (window.kiraPieces || []).slice(0, window.innerWidth < 640 ? 5 : 6);
    attend.hidden = pieces.length < 2;
    row.replaceChildren(arcs, ...pieces.map((text, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = text;
      button.addEventListener("click", () => { chosen = i; drawArcs(); });
      button.addEventListener("pointerenter", (event) => {
        if (event.pointerType === "mouse" && chosen !== i) { chosen = i; drawArcs(); }
      });
      return button;
    }));
    chosen = pieces.length - 1;
    if (!attend.hidden) drawArcs();
  }
  document.addEventListener("kira:pieces", fillAttention);
  fillAttention();
  if ("ResizeObserver" in window) new ResizeObserver(() => { if (!attend.hidden) drawArcs(); }).observe(row);
  if (moving() && below(attend)) {
    whenSeen(attend, () => {
      drawArcs();
      all("button", row).forEach((button, i) =>
        button.animate([{ opacity: 0, transform: "translateY(-44px)" }, { opacity: 1, transform: "none" }],
          { duration: 420, delay: i * 70, easing: EASE, fill: "backwards" }));
    }, 0.8);
  }

  // Presets: squares and table rows highlight each other.
  const squares = document.querySelector(".squares");
  const rowFor = (preset) => document.querySelector(`#presets tr[data-preset="${preset}"]`);
  const squareFor = (preset) => squares.querySelector(`[data-preset="${preset}"]`);
  squares.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    const on = button.getAttribute("aria-pressed") !== "true";
    all("button", squares).forEach((b) => {
      const mine = on && b === button;
      b.setAttribute("aria-pressed", String(mine));
      rowFor(b.dataset.preset).classList.toggle("on", mine);
    });
  });
  all("#presets tbody tr").forEach((tr) => {
    tr.addEventListener("pointerenter", () => squareFor(tr.dataset.preset).classList.add("on"));
    tr.addEventListener("pointerleave", () => squareFor(tr.dataset.preset).classList.remove("on"));
  });
  if (moving() && below(squares)) {
    const blocks = all("i", squares);
    blocks.forEach((block) => { block.style.transform = "scale(0)"; });
    whenSeen(squares, () => blocks.forEach((block, i) => {
      block.style.transform = "";
      block.animate([{ transform: "scale(0)" }, { transform: "none" }], { duration: 480, delay: i * 130, easing: EASE, fill: "backwards" });
    }), 0.5);
  }

  // Timing bars: every tip moves at the same speed, ten times slower than measured.
  const race = document.getElementById("race");
  function runRace() {
    if (!moving()) return;
    all(".lane", race).forEach((lane) => {
      const bar = lane.querySelector(".bar");
      const label = lane.querySelector("b");
      const duration = Number(bar.style.getPropertyValue("--hi")) * 10;
      [bar, label].forEach((n) => n.getAnimations().forEach((a) => a.cancel()));
      bar.animate([{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0 0 0)" }], { duration, easing: "linear", fill: "backwards" });
      label.animate([{ opacity: 0 }, { opacity: 0 }, { opacity: 1 }], { duration: duration + 180, fill: "backwards" });
    });
  }
  document.getElementById("race-run").addEventListener("click", runRace);
  if (below(race)) whenSeen(race, runRace, 0.4);

  // Data flow: the files travel from the script that writes them to the one that reads them.
  const flow = document.getElementById("flow");
  const steps = [...flow.children];
  function send(label, from, to, delay) {
    const packet = document.createElement("span");
    packet.className = "packet";
    packet.setAttribute("aria-hidden", "true");
    packet.textContent = label;
    flow.appendChild(packet);
    const animation = packet.animate(
      [
        { transform: `translate(0, ${from.offsetTop + 8}px)`, opacity: 0 },
        { opacity: 1, offset: 0.12 },
        { opacity: 1, offset: 0.85 },
        { transform: `translate(0, ${to.offsetTop + 8}px)`, opacity: 0 }
      ],
      { duration: 1500, delay, easing: "cubic-bezier(.45, 0, .25, 1)", fill: "both" }
    );
    animation.onfinish = () => packet.remove();
  }
  whenSeen(steps[0], () => {
    if (!moving()) return;
    send("train.bin", steps[0], steps[2], 300);
    send("ckpt.pt", steps[2], steps[3], 1700);
  }, 0.6);

  // Copy the commands
  const copy = document.getElementById("copy");
  const commands = document.getElementById("commands");
  const copyStatus = document.getElementById("copy-status");
  copy.hidden = false;
  let copyTimer = 0;
  copy.addEventListener("click", async () => {
    clearTimeout(copyTimer);
    try {
      await navigator.clipboard.writeText(commands.textContent.trim() + "\n");
      copy.textContent = "Copied";
      copyStatus.textContent = "Commands copied.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(commands);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = "Selected";
      copyStatus.textContent = "Copying is blocked here. The commands are selected, so copy them with your keyboard.";
    }
    copyTimer = setTimeout(() => { copy.textContent = "Copy"; copyStatus.textContent = ""; }, 2200);
  });

  // Headings arrive as pieces that close up into words.
  function mergeHeading(heading) {
    const text = heading.textContent;
    const parts = text.match(/\s?\S{1,2}|\s/g);
    heading.setAttribute("aria-label", text);
    const spans = parts.map((part) => {
      const span = document.createElement("span");
      span.className = "h-chip";
      span.setAttribute("aria-hidden", "true");
      span.textContent = part;
      return span;
    });
    // Words must still wrap as words, so keep each word's pieces together.
    const words = [];
    spans.forEach((span) => {
      if (!words.length || /^\s/.test(span.textContent)) {
        if (words.length) words.push(document.createTextNode(" "));
        span.textContent = span.textContent.trim();
        const word = document.createElement("span");
        word.style.whiteSpace = "nowrap";
        word.style.display = "inline-block";
        words.push(word);
      }
      words[words.length - 1].appendChild(span);
    });
    heading.replaceChildren(...words);
    const mid = (spans.length - 1) / 2;
    let last;
    spans.forEach((span, i) => {
      last = span.animate(
        [
          { transform: `translateX(${(i - mid) * 7}px)`, boxShadow: "0 0 0 1px #ccff00", opacity: 0 },
          { boxShadow: "0 0 0 1px #ccff00", opacity: 1, offset: 0.3 },
          { transform: "none", boxShadow: "0 0 0 1px rgba(204, 255, 0, 0)", opacity: 1 }
        ],
        { duration: 700, easing: EASE, fill: "backwards" }
      );
    });
    const restore = () => { heading.textContent = text; heading.removeAttribute("aria-label"); };
    if (last) last.onfinish = restore;
    else restore();
  }

  // Reveal what is still below the screen.
  if (moving() && canWatch) {
    all("main section h2:not(.minor)").filter((h) => !h.closest(".status") && below(h)).forEach((heading) => {
      heading.style.opacity = "0";
      whenSeen(heading, () => { heading.style.opacity = ""; mergeHeading(heading); }, 0.6);
    });
    all("section .lede, .arch, .squares, .table, .race, .flow > li, .toolrows > div, .warn, .code, section .note")
      .filter(below)
      .forEach((element) => {
        element.classList.add("k-wait");
        const show = () => {
          if (!element.classList.contains("k-wait")) return;
          element.classList.add("k-in");
          element.classList.remove("k-wait");
          setTimeout(() => element.classList.remove("k-in"), 600);
        };
        element.addEventListener("focusin", show, { once: true });
        whenSeen(element, show, 0.05);
      });
  }
})();
