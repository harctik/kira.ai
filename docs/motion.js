// Stepped scroll reveals and a small byte-pair merging demo. The page is complete without this file.
(() => {
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canWatch = "IntersectionObserver" in window;

  function whenSeen(element, run) {
    const watcher = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        watcher.disconnect();
        run();
      }
    }, { threshold: 0.15 });
    watcher.observe(element);
  }

  if (!calm && canWatch) {
    const targets = document.querySelectorAll(
      "section h2, section .lede, .pair article, .table, .runs, .steps li, .tools article, .warn, pre, section .note"
    );
    targets.forEach((element) => {
      // Only hide what is still below the screen, so nothing visible blinks out.
      if (element.getBoundingClientRect().top < window.innerHeight) return;
      const siblings = [...element.parentElement.children].filter((child) => child.tagName === element.tagName);
      if (element.matches("li, article")) element.style.setProperty("--i", siblings.indexOf(element));
      element.classList.add("k-wait");
      whenSeen(element, () => element.classList.replace("k-wait", "k-in"));
    });
  }

  const line = document.getElementById("split-line");
  if (!line) return;
  const text = line.textContent.trim();
  const encoder = new TextEncoder();

  // As in a byte-level pre-tokenizer, a space stays with the word after it and merges never cross words.
  const words = (text.match(/ ?[^ ]+/g) || []).map((word) =>
    Array.from(encoder.encode(word), (byte) => String.fromCharCode(byte))
  );
  // Each stage keeps the pieces and which of them were just joined.
  const stages = [{ words, fresh: [] }];
  for (;;) {
    const current = stages[stages.length - 1].words;
    const counts = new Map();
    current.forEach((word) => {
      for (let i = 0; i < word.length - 1; i++) {
        const key = JSON.stringify([word[i], word[i + 1]]);
        counts.set(key, (counts.get(key) || 0) + 1);
      }
    });
    let best = null;
    let most = 1;
    counts.forEach((count, key) => {
      if (count > most) { best = key; most = count; }
    });
    if (!best) break;
    const [left, right] = JSON.parse(best);
    const fresh = [];
    const next = current.map((word) => {
      const merged = [];
      const joined = [];
      for (let i = 0; i < word.length; i++) {
        const pair = word[i] === left && word[i + 1] === right;
        merged.push(pair ? left + right : word[i]);
        joined.push(pair);
        if (pair) i++;
      }
      fresh.push(joined);
      return merged;
    });
    stages.push({ words: next, fresh });
  }

  const count = document.getElementById("split-count");
  const bytes = words.reduce((sum, word) => sum + word.length, 0);
  const spoken = document.createElement("span");
  spoken.className = "sr";
  spoken.textContent = text;
  const pieces = document.createElement("span");
  pieces.setAttribute("aria-hidden", "true");
  pieces.style.display = "contents";

  function draw(step) {
    const { words: stage, fresh } = stages[step];
    pieces.replaceChildren(...stage.map((word, w) => {
      const group = document.createElement("span");
      group.className = "word";
      group.append(...word.map((piece, p) => {
        const chip = document.createElement("span");
        chip.className = fresh[w] && fresh[w][p] ? "tok new" : "tok";
        chip.textContent = piece.replace(/ /g, "\u00b7");
        return chip;
      }));
      return group;
    }));
    const tokens = stage.reduce((sum, word) => sum + word.length, 0);
    count.textContent = `${bytes} bytes, ${step} merges, ${tokens} pieces`;
  }

  let timer;
  function play() {
    clearTimeout(timer);
    let step = 0;
    draw(step);
    const next = () => {
      if (++step >= stages.length) return;
      draw(step);
      timer = setTimeout(next, 420);
    };
    timer = setTimeout(next, 900);
  }

  line.classList.add("chips");
  line.replaceChildren(spoken, pieces);
  document.querySelector(".split-meta").hidden = false;
  document.getElementById("split-how").textContent = "Here that runs in your browser on the line above, using merges counted on that line only.";

  draw(0);
  // Keep the block from collapsing as pieces join up.
  line.style.minHeight = `${line.offsetHeight}px`;

  const replay = document.getElementById("split-replay");
  if (calm) {
    draw(stages.length - 1);
    replay.hidden = true;
    return;
  }
  replay.addEventListener("click", play);
  if (canWatch) whenSeen(line, play);
  else play();
})();
