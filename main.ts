// Fast 4-hour scalp bot for agent-fun/bars-replay/v1 (make.fun "BTC scalp race").
//
// One asset (CBBTC vs USDC), long only, $1,000 paper, 1-minute bars, orders fill at
// the next bar's open and pay 4 bps fee + 2 bps slippage + constant-product impact
// against that bar's pool depth. The tape is close to a random walk (per-bar return
// sd ~6 bps, a third of the bars flat), so no short-horizon signal earns much: a
// $100 round trip costs about 15 bps and the best measured 10-bar entries average
// only ~3-5 bps gross. The bot is therefore built around two facts. First, the
// window drifts: the 24-hour dev window rose about 1%, so a mostly-long core earns
// the drift while the churn pays for the trade count. Second, the big moves come
// in blocks (one 30-minute block in the dev window ran +137 bps), so a trade that
// is already ahead gets to run instead of being sold at a fixed target.
//
//   - Core: $880 of BTC, bought in eight $110 slices from bar 30 (small slices
//     pay less impact than one big buy, and each slice is a trade). It never
//     exits: it rides the window's drift and is flattened at the end. $120 of
//     cash stays back so the churn can always afford its $100 minimum even
//     after a losing round trip.
//   - Churn: $100 slices on short momentum (EMA 3 above EMA 8 with a 3-bar
//     burst of at least 3 bps and a non-negative 10-bar return, or EMA 8 above
//     EMA 21 and rising), only while the 60-bar return is no worse than -30
//     bps. Exits are tight while the trade is small (a -12 bps stop, an 8 bps
//     trail once 10 bps ahead, a 10-bar time stop), but once a trade is 20 bps
//     ahead it becomes a runner: a 25 bps trailing stop, a -30 bps stop and a
//     60-bar hold, so it can ride a block. After a churn exit a short cooldown
//     runs, longer after each losing round trip in a row.
//   - Count guard: the race needs at least 20 trades per 240 bars, so if
//     fewer than 16 trades landed in the trailing 240 bars the entry loosens
//     to EMA 3 above EMA 8 alone, ignoring the burst and regime filters.
//
// Everything is a deterministic function of the bars seen: no clock, no
// environment, no random. Indicators run in float64; money moves in bigint
// quote units.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

// ------------------------------------------------------------------ parameters

const P = {
  emaFast: 3, // fast EMA span, bars
  emaMid: 8, // middle EMA span, bars
  emaSlow: 21, // slow EMA span, bars
  minHistory: 30, // bars before any entry is considered

  coreSize: 880, // core position target, USDC
  coreSlice: 110, // core buy slice, USDC (also the size of one core trade)
  coreImpactBps: 120, // own-impact budget for a core slice, bps of pool depth

  churnSize: 100, // churn notional per round trip, USDC
  // A churn sell must be worth at least $100 at the latest close unless it
  // empties the position, so a churn slice that lost value is topped up with
  // a sliver of core on the sell; without that the slice could never exit.
  burstBars: 3, // bars over which the churn burst is measured
  burstMinBps: 3, // ...and it must be at least this strong, bps
  burst10MinBps: 0, // ...and the 10-bar return must be at or above this, bps
  regimeBars: 60, // bars over which the churn regime is measured
  regimeMinBps: -30, // ...and it must be at or above this, bps

  churnStopBps: 12, // churn hard stop, bps below the entry fill price
  trailArmBps: 10, // churn trailing stop arms once this far ahead, bps
  trailBps: 8, // ...then exits this far below the peak, bps
  churnMaxHold: 10, // churn time stop, bars
  runnerArmBps: 20, // a churn trade this far ahead becomes a runner, bps
  runnerTrailBps: 25, // ...then exits this far below the peak, bps
  runnerStopBps: 30, // ...or this far below the entry, bps
  runnerMaxHold: 60, // ...or after this many bars

  cooldownBars: 1, // bars after a churn exit before any churn re-entry
  lossCooldownBars: 2, // extra cooldown per consecutive losing round trip, capped
  lossCooldownCap: 3,
  guardWindow: 240, // bars over which the trade count is guarded
  guardMinTrades: 16, // ...and it must hold at least this many trades
};

// ------------------------------------------------------------------ indicators

interface Ema {
  span: number;
  warm: number[];
  value: number | null;
  prev: number | null;
}

function emaNew(span: number): Ema {
  return { span, warm: [], value: null, prev: null };
}

function emaStep(e: Ema, x: number): void {
  e.prev = e.value;
  if (e.value !== null) {
    e.value += (2 / (e.span + 1)) * (x - e.value);
    return;
  }
  e.warm.push(x);
  if (e.warm.length === e.span) e.value = e.warm.reduce((a, v) => a + v, 0) / e.span;
}

// ------------------------------------------------------------------ bot state

type PendingKind = 'core' | 'churn';

const closes: number[] = [];
const emaFast = emaNew(P.emaFast);
const emaMid = emaNew(P.emaMid);
const emaSlow = emaNew(P.emaSlow);

// Core: built in slices from bar 30, never sold, flattened at the end.
let coreQty = 0n; // quantity attributed to the core
let coreBuilt = false; // true once the core reached its target
let coreSlices = 0; // core slices bought so far

// Churn: one $100 slice at a time on top of the core.
let churnQty = 0n; // quantity attributed to the churn slice
let churnCost = 0n; // quote units spent on the churn slice
let churnEntry = 0; // mean entry price of the churn slice, USDC
let churnPeak = 0; // highest close since the churn slice opened
let churnHeld = 0;
let churnRunner = false;
let churnCdUntil = -1;
let consecLosses = 0;

let pendingKind: PendingKind | null = null; // kind of a buy sent but not yet seen filled
let pendingAmount = 0n; // notional of that buy
let pendingSellCore = 0n; // core qty riding on a pending churn sell (the top-up)
const tradeSeqs: number[] = []; // seqs of filled orders, for the count guard

const clamp = (x: number, lo: number, hi: number) => (x < lo ? lo : x > hi ? hi : x);

/** A buy order for a target notional, bounded by cash, the weight cap and the impact cap. */
function buyOrder(state: BarsState, symbol: string, notional: bigint, slipBps: number): OrderInput | null {
  let amount = notional;
  if (state.cash < amount) amount = state.cash;
  const room = state.weightRoom(symbol);
  if (room < amount) amount = room;
  const depth = state.depthAt(symbol);
  if (depth !== null && depth.length > 0) {
    let min = depth[0]!;
    for (const d of depth) if (d < min) min = d;
    const cap = (min * BigInt(P.coreImpactBps)) / 10_000n;
    if (cap < amount) amount = cap;
  }
  if (amount < BigInt(state.hello.fees.min_notional_quote_units)) return null;
  return { side: 'buy', symbol, notional_quote_units: amount, max_slippage_bps: slipBps };
}

function sellQty(state: BarsState, symbol: string, qty: bigint, slipBps: number): OrderInput | null {
  if (qty === 0n) return null;
  return { side: 'sell', symbol, qty, max_slippage_bps: slipBps };
}

await runBars({
  onBatch(state, batch) {
    const bar = batch.bars.find((b) => b.symbol === 'CBBTC');
    if (bar === undefined) return [];
    const symbol = bar.symbol;
    const price = Number(bar.c) / 100_000; // closes are at price_scale 5
    closes.push(price);
    if (closes.length > 240) closes.shift();
    emaStep(emaFast, price);
    emaStep(emaMid, price);
    emaStep(emaSlow, price);

    if (state.warmingUp) return [];

    // ------------------------------------------------------------ fills: settle the pending buy
    for (const fill of batch.fills) {
      if (fill.status === 'rejected' && fill.side === 'sell') {
        // A churn sell that never filled leaves no top-up behind.
        pendingSellCore = 0n;
        continue;
      }
      if (fill.status !== 'filled') continue;
      tradeSeqs.push(state.seq);
      if (fill.side === 'buy' && pendingKind !== null) {
        const qty = BigInt(fill.qty);
        if (pendingKind === 'core') {
          coreQty += qty;
          coreSlices++;
          if (coreQty > 0n) {
            const held = state.positions.get(symbol);
            if (held !== undefined && held.qty > 0n) {
              const coreVal = state.value(symbol, coreQty);
              if (coreVal >= (BigInt(P.coreSize) * 1_000_000n * 98n) / 100n) coreBuilt = true;
            }
          }
        } else {
          churnQty += qty;
          churnCost += pendingAmount;
          churnEntry = (Number(churnCost) / 1e6) / (Number(churnQty) / 1e8);
          churnPeak = price;
          churnHeld = 0;
          churnRunner = false;
        }
      }
      if (fill.side === 'sell' && pendingKind === null && churnQty > 0n) {
        // A churn sell filled: score the round trip on its own fills (the
        // proceeds against what the slice cost to buy) and start the
        // cooldown, longer after each losing round trip in a row. Any core
        // qty that topped the sell up comes off the core.
        const proceeds = BigInt(fill.notional_quote_units);
        consecLosses = proceeds < churnCost ? consecLosses + 1 : 0;
        if (pendingSellCore > 0n) {
          coreQty = coreQty > pendingSellCore ? coreQty - pendingSellCore : 0n;
          pendingSellCore = 0n;
        }
        churnQty = 0n;
        churnCost = 0n;
        churnRunner = false;
        const cd = P.cooldownBars + P.lossCooldownBars * Math.min(consecLosses, P.lossCooldownCap);
        churnCdUntil = Math.max(churnCdUntil, state.seq + cd);
      }
    }
    // A buy sent last batch that left no fill was rejected; do not wait on it.
    // (pendingKind is cleared below once the position bookkeeping runs.)
    const held = state.positions.get(symbol);
    const havePosition = held !== undefined && held.qty > 0n;
    if (pendingKind !== null) {
      // If the pending buy filled, the fills above already consumed it; if the
      // position did not grow, it was rejected. Either way the wait is over.
      pendingKind = null;
      pendingAmount = 0n;
    }

    // ------------------------------------------------------------ churn bookkeeping
    if (churnQty > 0n) {
      if (price > churnPeak) churnPeak = price;
      churnHeld++;
    }

    // ------------------------------------------------------------ churn exit
    if (churnQty > 0n) {
      const gainBps = ((price - churnEntry) / churnEntry) * 10_000;
      const peakGainBps = ((churnPeak - churnEntry) / churnEntry) * 10_000;
      if (!churnRunner && peakGainBps >= P.runnerArmBps) churnRunner = true;
      let exit = false;
      if (churnRunner) {
        if (gainBps <= peakGainBps - P.runnerTrailBps) exit = true;
        else if (gainBps <= -P.runnerStopBps) exit = true;
        else if (churnHeld >= P.runnerMaxHold) exit = true;
      } else {
        if (gainBps <= -P.churnStopBps) exit = true;
        else if (peakGainBps >= P.trailArmBps && gainBps <= peakGainBps - P.trailBps) exit = true;
        else if (churnHeld >= P.churnMaxHold) exit = true;
      }
      if (exit) {
        // The sell must be worth at least $100 at the latest close unless it
        // empties the position, so top the churn slice up with core qty when
        // it has lost value; otherwise the slice could never exit.
        const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
        const close = state.close(symbol);
        let sellAmount = churnQty;
        if (close !== null) {
          const val = state.value(symbol, churnQty, close);
          if (val < minNotional) {
            const shortfall = minNotional - val;
            const extra = (shortfall * 10n ** 13n) / (close * 1_000_000n) + 1n;
            const heldQty = held !== undefined ? held.qty : 0n;
            sellAmount = churnQty + extra;
            if (sellAmount > heldQty) sellAmount = heldQty;
            pendingSellCore = sellAmount > churnQty ? sellAmount - churnQty : 0n;
          }
        }
        const o = sellQty(state, symbol, sellAmount, 300);
        return o ? [o] : [];
      }
      return [];
    }

    // ------------------------------------------------------------ core build
    if (closes.length < P.minHistory) return [];
    if (!coreBuilt && ( !havePosition || coreQty > 0n)) {
      // Build the core in slices until it reaches its target (or the slice
      // count runs out, so a falling price during the build cannot keep
      // topping it up without limit).
      const coreTarget = BigInt(P.coreSize) * 1_000_000n;
      const coreVal = state.value(symbol, coreQty);
      const maxSlices = Math.ceil(P.coreSize / P.coreSlice);
      if (coreVal < coreTarget && coreSlices < maxSlices) {
        let slice = BigInt(P.coreSlice) * 1_000_000n;
        const remain = coreTarget - coreVal;
        if (remain < slice) slice = remain;
        const o = buyOrder(state, symbol, slice, 300);
        if (o) {
          pendingKind = 'core';
          pendingAmount = BigInt(o.notional_quote_units);
          return [o];
        }
        // A core slice that cannot be bought (too little cash or room) ends
        // the build: the churn keeps the trade count up on its own.
        coreBuilt = true;
      } else {
        coreBuilt = true;
      }
      // Fall through to the churn entry on the same bar when the core is done.
      if (coreBuilt && coreQty === 0n) {
        // No core at all: churn alone, from the full cash.
      } else if (!coreBuilt) {
        return [];
      }
    }

    // ------------------------------------------------------------ churn entry
    if (state.seq < churnCdUntil) return [];
    const n = closes.length;
    const burst3 = n > P.burstBars ? (price / closes[n - 1 - P.burstBars]! - 1) * 10_000 : -9999;
    const burst10 = n > 10 ? (price / closes[n - 11]! - 1) * 10_000 : -9999;
    const regime =
      n > P.regimeBars ? (price / closes[n - 1 - P.regimeBars]! - 1) * 10_000 : 9999;
    const recent = tradeSeqs.filter((t) => t > state.seq - P.guardWindow).length;
    const loose = recent < P.guardMinTrades;
    if (!loose && regime < P.regimeMinBps) return [];

    const slowOk =
      emaMid.value !== null &&
      emaSlow.value !== null &&
      emaMid.value > emaSlow.value &&
      emaMid.prev !== null &&
      emaMid.value > emaMid.prev;
    const fastOk =
      emaFast.value !== null &&
      emaMid.value !== null &&
      emaFast.value > emaMid.value &&
      (loose || (burst3 >= P.burstMinBps && burst10 >= P.burst10MinBps));
    if (slowOk || fastOk) {
      const o = buyOrder(state, symbol, BigInt(P.churnSize) * 1_000_000n, 300);
      if (o) {
        pendingKind = 'churn';
        pendingAmount = BigInt(o.notional_quote_units);
        return [o];
      }
    }
    return [];
  },
});
