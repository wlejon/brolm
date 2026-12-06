#!/usr/bin/env -S bronze run
// Generates src/detail/unicode_tables.h — the Unicode property tables behind
// brolm::detail::unicode (include/brolm/detail/unicode.h): general categories
// L and N, White_Space, and NFC data (combining classes, full canonical
// decompositions, primary composites, NFC quick-check).
//
// Reads official Unicode 16.0.0 UCD files (UnicodeData.txt and
// CompositionExclusions.txt), fetching them on demand via curl into a cache
// directory unless --ucd-dir is supplied. Offline, one-off; output is checked in.
//
// Usage: bronze run scripts/gen_unicode_tables.js -- [out-path] [--ucd-dir DIR]

const UNICODE_VERSION = "16.0.0";
const UCD_BASE_URL = `https://www.unicode.org/Public/${UNICODE_VERSION}/ucd`;
const MAX_CP = 0x110000;
const S_BASE = 0xAC00, S_COUNT = 11172;
const V_BASE = 0x1161, V_COUNT = 21;
const T_BASE = 0x11A7, T_COUNT = 28;

// White_Space property (PropList.txt), stable since Unicode 6.3.
const WHITE_SPACE = [
    [0x09, 0x0D], [0x20, 0x20], [0x85, 0x85], [0xA0, 0xA0],
    [0x1680, 0x1680], [0x2000, 0x200A], [0x2028, 0x2029],
    [0x202F, 0x202F], [0x205F, 0x205F], [0x3000, 0x3000],
];

function usage() {
    console.log(
        "Usage: bronze run scripts/gen_unicode_tables.js -- [out-path] [--ucd-dir DIR]\n\n" +
        `Generates src/detail/unicode_tables.h from Unicode ${UNICODE_VERSION} UCD data.\n\n` +
        "Options:\n" +
        "  --ucd-dir DIR   Directory containing UnicodeData.txt & CompositionExclusions.txt\n" +
        "                  (if omitted, fetched via curl into a temp cache directory)\n" +
        "  -h, --help      Show this help message and exit"
    );
}

const isHangul = (cp) => cp >= S_BASE && cp < S_BASE + S_COUNT;
const hex4 = (n) => "0x" + n.toString(16).toUpperCase().padStart(4, "0");

function ensureUcdFile(ucdDir, name, allowFetch) {
    const dest = Bronze.path.join(ucdDir, name);
    if (Bronze.fs.isFile(dest)) return dest;
    if (!allowFetch) { console.error(`error: missing UCD file: ${dest}`); Bronze.exit(1); }
    Bronze.fs.mkdir(ucdDir);
    const url = `${UCD_BASE_URL}/${name}`;
    const part = dest + ".part";
    console.log(`fetching ${url} ...`);
    const r = Bronze.exec(["curl", "-fsSL", "-o", part, url]);
    if (r.status !== 0) {
        Bronze.fs.unlink(part);
        console.error(`error: curl failed (${r.status}) for ${url}: ${r.stderr}`);
        Bronze.exit(1);
    }
    Bronze.fs.rename(part, dest);
    return dest;
}

function parseUnicodeData(text) {
    const catFirst = new Uint8Array(MAX_CP);
    const ccc = new Uint8Array(MAX_CP);
    const canonDecomp = new Map();
    let rangeStart = -1, rangeGc = 0;

    for (const raw of text.split("\n")) {
        const line = raw.trim();
        if (!line || line[0] === "#") continue;
        const f = line.split(";");
        if (f.length < 6) continue;
        const cp = parseInt(f[0], 16);
        const name = f[1];
        const gc = f[2].length > 0 ? f[2].charCodeAt(0) : 0;
        const comb = parseInt(f[3], 10) || 0;
        const dec = f[5].trim();

        if (name.endsWith(", First>")) { rangeStart = cp; rangeGc = gc; continue; }
        if (name.endsWith(", Last>")) {
            if (rangeStart >= 0) {
                for (let c = rangeStart; c <= cp; c++) catFirst[c] = rangeGc;
                rangeStart = -1;
            }
            continue;
        }
        catFirst[cp] = gc;
        ccc[cp] = comb;
        if (dec.length > 0 && dec[0] !== "<" && !isHangul(cp)) {
            const seq = dec.split(" ").filter(Boolean).map((s) => parseInt(s, 16));
            if (seq.length > 0) canonDecomp.set(cp, seq);
        }
    }
    return { catFirst, ccc, canonDecomp };
}

function parseExclusions(text) {
    const excluded = new Set();
    for (const raw of text.split("\n")) {
        const hash = raw.indexOf("#");
        const body = (hash >= 0 ? raw.slice(0, hash) : raw).trim();
        if (!body) continue;
        const tok = body.split(/\s+/)[0];
        const dots = tok.indexOf("..");
        if (dots >= 0) {
            const lo = parseInt(tok.slice(0, dots), 16);
            const hi = parseInt(tok.slice(dots + 2), 16);
            for (let c = lo; c <= hi; c++) excluded.add(c);
        } else {
            excluded.add(parseInt(tok, 16));
        }
    }
    return excluded;
}

function makeRanges(pred) {
    const out = [];
    let lo = -1;
    for (let cp = 0; cp < MAX_CP; cp++) {
        if (pred(cp)) { if (lo < 0) lo = cp; }
        else if (lo >= 0) { out.push([lo, cp - 1]); lo = -1; }
    }
    if (lo >= 0) out.push([lo, MAX_CP - 1]);
    return out;
}

function makeValueRanges(arr) {
    const out = [];
    let lo = 0, cur = 0;
    for (let cp = 0; cp < MAX_CP; cp++) {
        const v = arr[cp];
        if (v !== cur) {
            if (cur !== 0) out.push([lo, cp - 1, cur]);
            lo = cp; cur = v;
        }
    }
    if (cur !== 0) out.push([lo, MAX_CP - 1, cur]);
    return out;
}

function canonicalOrder(seq, ccc) {
    for (let i = 1; i < seq.length; i++) {
        const c = ccc[seq[i]];
        if (c === 0) continue;
        let j = i;
        while (j > 0 && ccc[seq[j - 1]] > c) {
            const tmp = seq[j]; seq[j] = seq[j - 1]; seq[j - 1] = tmp;
            j--;
        }
    }
}

function parseArgs(args) {
    let outPath = "", ucdDir = "";
    for (let i = 0; i < args.length; i++) {
        const a = args[i];
        if (a === "-h" || a === "--help") { usage(); Bronze.exit(0); }
        else if (a === "--ucd-dir") {
            if (i + 1 >= args.length) { console.error("error: --ucd-dir needs a value"); Bronze.exit(2); }
            ucdDir = args[++i];
        } else if (a.startsWith("-")) {
            console.error(`error: unknown option '${a}'`); usage(); Bronze.exit(2);
        } else if (!outPath) {
            outPath = a;
        } else {
            console.error(`error: unexpected argument '${a}'`); Bronze.exit(2);
        }
    }
    if (!outPath) outPath = Bronze.path.join(Bronze.cwd(), "src", "detail", "unicode_tables.h");
    return { outPath, ucdDir };
}

function main() {
    let { outPath, ucdDir } = parseArgs(Bronze.args);
    const allowFetch = !ucdDir;
    if (!ucdDir) ucdDir = Bronze.path.join(Bronze.fs.tempDir(), `brolm-ucd-${UNICODE_VERSION}`);

    const udPath = ensureUcdFile(ucdDir, "UnicodeData.txt", allowFetch);
    const exPath = ensureUcdFile(ucdDir, "CompositionExclusions.txt", allowFetch);
    const { catFirst, ccc, canonDecomp } = parseUnicodeData(Bronze.fs.readText(udPath));
    const exclusions = parseExclusions(Bronze.fs.readText(exPath));

    const L_CODE = "L".charCodeAt(0), N_CODE = "N".charCodeAt(0);
    const letters = makeRanges((cp) => catFirst[cp] === L_CODE);
    const numbers = makeRanges((cp) => catFirst[cp] === N_CODE);
    const cccRanges = makeValueRanges(ccc);

    const nfdMemo = new Map();
    function expandNfd(cp) {
        if (nfdMemo.has(cp)) return nfdMemo.get(cp);
        const d = canonDecomp.get(cp);
        if (!d) return [cp];
        const out = [];
        for (const c of d) {
            for (const sub of expandNfd(c)) out.push(sub);
        }
        canonicalOrder(out, ccc);
        nfdMemo.set(cp, out);
        return out;
    }

    const decomp = [];
    const compose = [];
    const composeMap = new Map();
    for (let cp = 0; cp < MAX_CP; cp++) {
        const d = canonDecomp.get(cp);
        if (!d) continue;
        decomp.push([cp, expandNfd(cp)]);
        if (d.length === 2 && !exclusions.has(cp) && ccc[d[0]] === 0 && ccc[cp] === 0) {
            compose.push([d[0], d[1], cp]);
            composeMap.set(d[0] * MAX_CP + d[1], cp);
        }
    }
    compose.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));

    function nfcEqualsSelf(cp, nfdSeq) {
        const seq = nfdSeq.slice();
        let starterIdx = -1, lastCcc = -1;
        for (let i = 0; i < seq.length; i++) {
            const ch = seq[i], c = ccc[ch];
            if (starterIdx >= 0 && (lastCcc === 0 || lastCcc < c)) {
                const comp = composeMap.get(seq[starterIdx] * MAX_CP + ch);
                if (comp !== undefined) { seq[starterIdx] = comp; seq[i] = -1; continue; }
            }
            if (c === 0) { starterIdx = i; lastCcc = 0; }
            else { lastCcc = c; }
        }
        let count = 0, only = -1;
        for (const ch of seq) { if (ch >= 0) { count++; only = ch; } }
        return count === 1 && only === cp;
    }

    const qcNo = new Set();
    for (const [cp, nfdSeq] of decomp) {
        if (!nfcEqualsSelf(cp, nfdSeq)) qcNo.add(cp);
    }
    const qcMaybe = new Set();
    for (const entry of compose) qcMaybe.add(entry[1]);
    for (let c = V_BASE; c < V_BASE + V_COUNT; c++) qcMaybe.add(c);
    for (let c = T_BASE + 1; c < T_BASE + T_COUNT; c++) qcMaybe.add(c);

    const noRanges = makeRanges((cp) => qcNo.has(cp));
    const maybeRanges = makeRanges((cp) => qcMaybe.has(cp));

    const pool = [], decompIndex = [];
    for (const [cp, seq] of decomp) {
        decompIndex.push([cp, pool.length, seq.length]);
        for (const c of seq) pool.push(c);
    }
    if (pool.length >= 65536) { console.error("error: decomp pool exceeds uint16"); Bronze.exit(1); }

    const lines = [];
    const w = (s) => lines.push(s);
    const emitRows = (items, perRow) => {
        for (let i = 0; i < items.length; i += perRow)
            w("    " + items.slice(i, i + perRow).join(",") + ",");
    };
    const emitRanges = (name, rs, comment) => {
        w(`// ${comment} (${rs.length} ranges)`);
        w(`inline constexpr Range ${name}[] = {`);
        emitRows(rs.map(([lo, hi]) => `{${hex4(lo)},${hex4(hi)}}`), 6);
        w("};");
        w("");
    };

    w("// GENERATED by scripts/gen_unicode_tables.js — do not edit by hand.");
    w("//");
    w("// Unicode property tables for brolm::detail::unicode, produced from");
    w(`// official Unicode ${UNICODE_VERSION} UCD data (UnicodeData.txt, CompositionExclusions.txt).`);
    w("// Regenerate when Hugging Face `tokenizers` moves to a newer Unicode version.");
    w("#pragma once");
    w("");
    w("#include <cstdint>");
    w("");
    w("namespace brolm::detail::unicode::tables {");
    w("");
    w(`inline constexpr const char* kUnicodeVersion = "${UNICODE_VERSION}";`);
    w("");
    w("struct Range { uint32_t lo, hi; };            // inclusive");
    w("struct CccRange { uint32_t lo, hi; uint8_t ccc; };");
    w("struct Decomp { uint32_t cp; uint16_t offset; uint8_t len; };");
    w("struct Compose { uint32_t first, second, composite; };");
    w("");

    emitRanges("kLetter", letters, "General category L (\\p{L})");
    emitRanges("kNumber", numbers, "General category N (\\p{N})");
    emitRanges("kWhiteSpace", WHITE_SPACE, "White_Space property (the regex crate's / Oniguruma's \\s)");
    emitRanges("kNfcQcNo", noRanges, "NFC_Quick_Check = No");
    emitRanges("kNfcQcMaybe", maybeRanges, "NFC_Quick_Check = Maybe");

    w(`// Canonical_Combining_Class, nonzero runs only (${cccRanges.length} ranges)`);
    w("inline constexpr CccRange kCcc[] = {");
    emitRows(cccRanges.map(([lo, hi, v]) => `{${hex4(lo)},${hex4(hi)},${v}}`), 5);
    w("};");
    w("");

    w(`// Full canonical decompositions (NFD), sorted by code point (${decompIndex.length} entries); Hangul syllables are algorithmic`);
    w("inline constexpr Decomp kDecomp[] = {");
    emitRows(decompIndex.map(([cp, off, n]) => `{${hex4(cp)},${off},${n}}`), 5);
    w("};");
    w("");

    w(`inline constexpr uint32_t kDecompPool[] = {  // ${pool.length} code points`);
    emitRows(pool.map(hex4), 10);
    w("};");
    w("");

    w(`// Primary composites, sorted by (first, second) (${compose.length} pairs)`);
    w("inline constexpr Compose kCompose[] = {");
    emitRows(compose.map(([a, b, c]) => `{${hex4(a)},${hex4(b)},${hex4(c)}}`), 4);
    w("};");
    w("");
    w("}  // namespace brolm::detail::unicode::tables");

    Bronze.fs.writeText(outPath, lines.join("\n") + "\n");
    console.log(
        `wrote ${outPath}: Unicode ${UNICODE_VERSION}, ` +
        `${letters.length} L ranges, ${numbers.length} N ranges, ${cccRanges.length} ccc runs, ` +
        `${decompIndex.length} decompositions (${pool.length} pool), ` +
        `${compose.length} composites, QC no/maybe ${noRanges.length}/${maybeRanges.length}`
    );
}

main();
