// Exercise the report's actual SVG renderer and controls without a browser dependency.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attrs = { height: 320 };
    this.style = {};
    this.events = {};
  }
  get firstChild() { return this.children[0]; }
  appendChild(child) { this.children.push(child); }
  removeChild() { this.children.shift(); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  getBoundingClientRect() { return { left: 0, width: 1068 }; }
  addEventListener(name, fn) { this.events[name] = fn; }
  querySelectorAll() { return []; }
}

const elements = {};
const get = id => (elements[id] ??= new Element(id));
const document = { getElementById: get, createElementNS: (_, tag) => new Element(tag) };
const minute = 60000;
const series = fn => Array.from({ length: 152 }, (_, i) => fn(i));
const data = {
  coins: ["AAA"], types: ["entry_ema_anchor_long", "close_ema_anchor_long"],
  start_ms: 0, end_ms: 160 * minute, filters: { coins: [] }, analysis: {},
  equity: { t: [], equity: [] }, episodes: { start_ms: [] },
  fills: {
    t: series(i => (i + 1) * minute), type: series(i => i ? 1 : 0), coin: series(() => 0),
    price: series(i => i === 0 ? 10 : i === 151 ? 11 : 9), qty: series(i => i ? -1 : 151),
    pnl: series(i => i === 0 ? 0 : i === 151 ? 1 : -1), pnl_fraction: [],
    psize: series(i => 151 - i), pprice: series(() => 10), we: series(i => (151 - i) / 200),
  },
  candles: {},
};

function candles(count, minutes) {
  const values = v => Array(count).fill(v);
  return { interval_ms: minutes * minute, start_ms: 0, end_ms: count * minutes * minute,
    bars: { t0: 0, dt: [0, ...values(1).slice(1)], o: values(10), h: values(12), l: values(8), c: values(10) } };
}
data.candles.AAA = { overview: candles(32, 5), details: [] };
function render() {
  vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), { DATA: data, document, window: new Element() });
}
render();

const price = get("price"), flow = get("flow");
const paths = () => price.children.filter(e => e.tag === "path");
const marks = () => price.children.flatMap(e => e.children).filter(e => e.attrs["data-k"] != null);
const flowStarts = () => flow.children.find(e => e.tag === "g").children.map(e => +e.attrs["data-k"] / minute);
const moves = path => path.attrs.d.match(/M/g).length;
assert.equal(moves(paths().find(e => e.attrs["stroke-dasharray"])), 1);
assert.equal(moves(paths().find(e => e.attrs.fill === "var(--loss)")), 150);
assert.equal(moves(paths().find(e => e.attrs.fill === "var(--win)")), 1);
assert.equal(marks().length, 1);
assert.match(get("glyph-legend").innerHTML, /strategy close/);
assert.match(get("taxonomy").innerHTML, /strategy close/);
// The padded view starts before midnight. Bins still start on the UTC grid.
assert.deepEqual(flowStarts(), Array.from({ length: 31 }, (_, i) => i * 5));
const densePrices = paths().filter(e => e.attrs["pointer-events"] === "none")
  .flatMap(e => Array.from(e.attrs.d.matchAll(/M([\d.]+),([\d.]+)/g), m => [+m[1], +m[2] + 2]));
get("detail-all").events.click();
assert.equal(marks().length, 152);
const circles = marks().filter(e => e.tag === "circle");
assert.equal(densePrices.length, circles.length);
circles.forEach(({ attrs }, i) => {
  assert(Math.abs(densePrices[i][0] - attrs.cx) < 0.051);
  assert(Math.abs(densePrices[i][1] - attrs.cy) < 0.051);
});
assert.equal(flow.style.display, "none");
get("detail-all").events.click();

// Brush away just the last close. At 150 all closes are individually interactive.
const overlay = price.children.find(e => e.events.mousedown);
overlay.events.mousedown({ clientX: 58, preventDefault() {} });
price.events.mouseup({ clientX: 58 + 1000 * (151.5 + 3.2) / 166.4 });
assert.equal(marks().length, 151);
assert.equal(flow.style.display, "none");

// A missing native bar must not shift later two-minute candles relative to flow.
const tier = candles(1100, 1);
tier.bars.dt[25] = 2;
data.candles.AAA.overview = tier;
data.end_ms = 1100 * minute;
data.fills.t = series(i => (i * 7 + 1) * minute);
render();
const starts = flowStarts();
assert.deepEqual(starts, data.fills.t.slice(1).map(t => Math.floor(t / (2 * minute)) * 2));
const wicks = price.children.find(e => e.tag === "g").children.filter(e => e.tag === "line");
const centers = flow.children.find(e => e.tag === "g").children.map(e => +e.attrs.x + e.attrs.width / 2);
for (const center of centers) assert(wicks.some(w => Math.abs(+w.attrs.x1 - center) < 1e-6));

data.candles = {};
render();
assert.deepEqual(flowStarts(), starts);

// A second position at the same price must not bridge a flat period.
data.fills.psize[60] = 0;
data.fills.type[61] = 0;
data.fills.pprice.fill(11, 80);
render();
assert.equal(moves(paths().find(e => e.attrs["stroke-dasharray"])), 3);
