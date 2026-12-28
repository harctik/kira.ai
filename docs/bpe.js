// Byte-pair encoding training, following the rules the Hugging Face BpeTrainer uses in
// prepare_data.py: byte-level pre-tokens, 256 byte characters in the starting alphabet,
// the most frequent pair first, ties broken by the lower pair of ids, and pairs seen
// only once left alone. tests/test_playground_parity.py compares the two.
// Used by the page in the browser and by that test under Node.
(function (root) {
  "use strict";

  const PRETOKEN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu;
  const SPECIAL_COUNT = 5;
  const MIN_PAIR_COUNT = 2;
  const VOCAB_SIZE = 8192;

  // The byte-level pre-tokenizer writes every byte as one printable character.
  const BYTE_CHARS = (() => {
    const printable = (b) => (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const chars = [];
    let shifted = 0;
    for (let b = 0; b < 256; b++) chars.push(String.fromCharCode(printable(b) ? b : 256 + shifted++));
    return chars;
  })();
  const CHAR_BYTES = new Map(BYTE_CHARS.map((c, b) => [c, b]));
  const ALPHABET = [...BYTE_CHARS].sort();

  const encoder = new TextEncoder();
  const strict = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

  function preTokens(text) {
    return (text.match(PRETOKEN) || []).map((word) =>
      Array.from(encoder.encode(word), (byte) => BYTE_CHARS[byte])
    );
  }

  // Readable form of a token. A token that holds only part of a character shows its bytes.
  function show(token) {
    const bytes = Uint8Array.from(token, (c) => CHAR_BYTES.get(c));
    try {
      const text = strict.decode(bytes);
      return { text: text.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\r/g, "␍").replace(/\t/g, "⇥"), partial: false };
    } catch {
      return { text: Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join(" "), partial: true };
    }
  }

  // Each stage holds, per word, its pieces as { t: byte characters, at: first byte offset }.
  // Words a merge does not touch are shared between stages.
  function train(text) {
    const ids = new Map(ALPHABET.map((c, i) => [c, SPECIAL_COUNT + i]));
    let size = SPECIAL_COUNT + ALPHABET.length;
    let words = preTokens(text).map((chars) => chars.map((t, at) => ({ t, at })));
    const stages = [words];
    const merges = [];

    while (size < VOCAB_SIZE) {
      const pairs = new Map();
      for (const word of words) {
        for (let i = 0; i < word.length - 1; i++) {
          const left = ids.get(word[i].t);
          const right = ids.get(word[i + 1].t);
          const key = left * 65536 + right;
          const pair = pairs.get(key);
          if (pair) pair.count++;
          else pairs.set(key, { key, left: word[i].t, right: word[i + 1].t, count: 1 });
        }
      }
      let best = null;
      for (const pair of pairs.values()) {
        if (!best || pair.count > best.count || (pair.count === best.count && pair.key < best.key)) best = pair;
      }
      if (!best || best.count < MIN_PAIR_COUNT) break;

      const joined = best.left + best.right;
      if (!ids.has(joined)) ids.set(joined, size++);

      words = words.map((word) => {
        let next = null;
        for (let i = 0; i < word.length; i++) {
          if (i + 1 < word.length && word[i].t === best.left && word[i + 1].t === best.right) {
            if (!next) next = word.slice(0, i);
            next.push({ t: joined, at: word[i].at });
            i++;
          } else if (next) {
            next.push(word[i]);
          }
        }
        return next || word;
      });
      merges.push({ left: best.left, right: best.right, count: best.count });
      stages.push(words);
    }

    const bytes = stages[0].reduce((sum, word) => sum + word.length, 0);
    return { bytes, merges, stages };
  }

  const api = { train, show, preTokens };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.KiraBPE = api;
})(typeof self !== "undefined" ? self : this);
