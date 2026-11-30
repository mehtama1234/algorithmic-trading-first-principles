const STARTING_CASH = 100000;
const ASK = 100.04;
const BID = 100.00;
const MARK = 100.40;
const MAX_SHARES = 1000;
const COMMISSION = 3.5;
const SLIPPAGE = 0.01;

function money(value) {
  return value.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });
}

function signedNumber(value, digits = 2) {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(digits)}`;
}

function computeTradingState(signal) {
  const targetShares = Math.round(signal * MAX_SHARES);
  const side = targetShares > 0 ? "Buy" : targetShares < 0 ? "Sell" : "Flat";
  const quantity = Math.abs(targetShares);
  const executionPrice = targetShares >= 0 ? ASK + SLIPPAGE : BID - SLIPPAGE;
  const spreadPaid = quantity * ((ASK - BID) / 2);
  const slippagePaid = quantity * SLIPPAGE;
  const explicitCommission = quantity === 0 ? 0 : COMMISSION;
  const cost = quantity === 0 ? 0 : spreadPaid + slippagePaid + explicitCommission;
  // executionPrice already incorporates crossing half the spread plus slippage,
  // so only explicit commission is deducted separately from cash.
  const cashAfterFill = STARTING_CASH - targetShares * executionPrice - explicitCommission;
  const equity = cashAfterFill + targetShares * MARK;
  const adverseMoveRisk = Math.abs(targetShares * MARK * 0.015);
  return {
    signal,
    targetShares,
    side,
    quantity,
    executionPrice,
    spreadPaid,
    slippagePaid,
    explicitCommission,
    cost,
    cashAfterFill,
    equity,
    adverseMoveRisk
  };
}

if (typeof document !== "undefined") {
  const signalInput = document.getElementById("signalStrength");
  const signalOut = document.getElementById("signalOut");
  const signalMeter = document.getElementById("signalMeter");
  const signalText = document.getElementById("signalText");
  const signalLabel = document.getElementById("signalLabel");
  const targetLabel = document.getElementById("targetLabel");
  const orderLabel = document.getElementById("orderLabel");
  const execOrder = document.getElementById("execOrder");
  const fillPrice = document.getElementById("fillPrice");
  const fillPriceDesc = document.getElementById("fillPriceDesc");
  const tradeCost = document.getElementById("tradeCost");
  const ledgerPosition = document.getElementById("ledgerPosition");
  const ledgerCash = document.getElementById("ledgerCash");
  const ledgerEquity = document.getElementById("ledgerEquity");
  const capText = document.getElementById("capText");
  const lossText = document.getElementById("lossText");

  function updateTradingState() {
    const state = computeTradingState(Number(signalInput.value));
    const {
      signal,
      targetShares,
      side,
      quantity,
      executionPrice,
      cost,
      cashAfterFill,
      equity,
      adverseMoveRisk
    } = state;

    signalOut.textContent = signedNumber(signal);
    signalMeter.style.width = `${(signal + 1) * 50}%`;
    signalMeter.style.background = signal >= 0 ? "var(--green)" : "var(--red)";
    signalText.textContent =
      signal > 0
        ? "Positive signal: policy wants a long position."
        : signal < 0
          ? "Negative signal: policy wants a short position."
          : "Flat signal: policy should avoid directional exposure.";
    signalLabel.textContent = signedNumber(signal);
    targetLabel.textContent = `${targetShares >= 0 ? "+" : ""}${targetShares} shares`;
    orderLabel.textContent = quantity === 0 ? "No order" : `${side} ${quantity} shares`;
    execOrder.textContent = quantity === 0 ? "None" : `${side} ${quantity}`;
    fillPrice.textContent = quantity === 0 ? "-" : executionPrice.toFixed(2);
    if (fillPriceDesc) {
      fillPriceDesc.textContent =
        targetShares > 0
          ? "Ask plus slippage for a buy order."
          : targetShares < 0
            ? "Bid minus slippage for a sell order."
            : "No fill when signal is flat.";
    }
    tradeCost.textContent = money(cost);
    ledgerPosition.textContent = `${targetShares} shares`;
    ledgerCash.textContent = money(cashAfterFill);
    ledgerEquity.textContent = money(equity);
    capText.textContent = `Current target uses ${Math.abs((targetShares / MAX_SHARES) * 100).toFixed(0)}% of the ${MAX_SHARES.toLocaleString()} share cap.`;
    lossText.textContent = `A 1.5% adverse move risks about ${money(adverseMoveRisk)} before stop behavior.`;
  }

  signalInput.addEventListener("input", updateTradingState);
  updateTradingState();
}

const SAMPLE_BARS = [
  100.0, 100.8, 101.6, 102.5, 101.9, 100.4, 99.2, 98.5, 99.6, 101.0,
  102.4, 103.8, 104.2, 103.0, 101.5, 100.8, 102.1, 103.6, 105.0, 106.2
];

function simulateMultiBarBacktest(bars = SAMPLE_BARS, strategy = "momentum", includeCosts = true) {
  let cash = STARTING_CASH;
  let shares = 0;
  let peak = STARTING_CASH;
  let maxDrawdown = 0;
  let totalFriction = 0;
  let tradeCount = 0;
  const halfSpread = includeCosts ? 0.02 : 0;
  const slip = includeCosts ? SLIPPAGE : 0;
  const comm = includeCosts ? COMMISSION : 0;
  const history = [];

  for (let i = 0; i < bars.length; i += 1) {
    const mark = bars[i];
    let targetShares = shares;
    if (strategy === "buy_hold") {
      targetShares = 350;
    } else if (i >= 3) {
      const trend = mark - bars[i - 3];
      if (strategy === "momentum") {
        targetShares = trend > 0.5 ? 350 : trend < -0.5 ? -350 : 0;
      } else if (strategy === "mean_reversion") {
        targetShares = trend < -0.5 ? 350 : trend > 0.5 ? -350 : 0;
      }
    }

    const delta = targetShares - shares;
    if (delta !== 0) {
      const qty = Math.abs(delta);
      const direction = delta > 0 ? 1 : -1;
      const fillPrice = mark + direction * (halfSpread + slip);
      const implicit = qty * (halfSpread + slip);
      // Verified non-double-counting rule: fillPrice embeds half-spread + slippage
      cash -= delta * fillPrice + comm;
      shares += delta;
      totalFriction += implicit + comm;
      tradeCount += 1;
    }

    const equity = cash + shares * mark;
    if (equity > peak) peak = equity;
    const dd = (equity - peak) / peak;
    if (dd < maxDrawdown) maxDrawdown = dd;
    history.push({ bar: i + 1, mark, shares, cash, equity, drawdown: dd, totalFriction, tradeCount });
  }
  return {
    strategy,
    includeCosts,
    finalEquity: history[history.length - 1].equity,
    totalReturn: (history[history.length - 1].equity - STARTING_CASH) / STARTING_CASH,
    maxDrawdown,
    totalFriction,
    tradeCount,
    history
  };
}

if (typeof document !== "undefined") {
  const mbStrategy = document.getElementById("mbStrategy");
  const mbIncludeCosts = document.getElementById("mbIncludeCosts");
  const mbStepBtn = document.getElementById("mbStepBtn");
  const mbRunAllBtn = document.getElementById("mbRunAllBtn");
  const mbResetBtn = document.getElementById("mbResetBtn");
  const mbBarOut = document.getElementById("mbBarOut");
  const mbEquityOut = document.getElementById("mbEquityOut");
  const mbRiskOut = document.getElementById("mbRiskOut");
  const mbLog = document.getElementById("mbLog");

  if (mbStrategy && mbBarOut) {
    let mbCursor = 0;
    let mbResult = simulateMultiBarBacktest(SAMPLE_BARS, mbStrategy.value, mbIncludeCosts.checked);

    function renderMultiBar() {
      const row = mbResult.history[mbCursor];
      const retPct = ((row.equity - STARTING_CASH) / STARTING_CASH) * 100;
      mbBarOut.textContent = `Bar ${row.bar}/${SAMPLE_BARS.length} · ${money(row.mark)}`;
      mbEquityOut.textContent = `${money(row.equity)} (${retPct >= 0 ? "+" : ""}${retPct.toFixed(2)}%)`;
      mbRiskOut.textContent = `${(mbResult.maxDrawdown * 100).toFixed(2)}% · ${money(row.totalFriction)}`;
      mbLog.textContent = `Position: ${row.shares} sh | Cash: ${money(row.cash)} | Trades: ${row.tradeCount}`;
    }

    function resetMultiBar() {
      mbResult = simulateMultiBarBacktest(SAMPLE_BARS, mbStrategy.value, mbIncludeCosts.checked);
      mbCursor = 0;
      renderMultiBar();
    }

    mbStrategy.addEventListener("change", resetMultiBar);
    mbIncludeCosts.addEventListener("change", resetMultiBar);
    mbStepBtn.addEventListener("click", () => {
      mbCursor = Math.min(mbCursor + 1, SAMPLE_BARS.length - 1);
      renderMultiBar();
    });
    mbRunAllBtn.addEventListener("click", () => {
      mbCursor = SAMPLE_BARS.length - 1;
      renderMultiBar();
    });
    mbResetBtn.addEventListener("click", resetMultiBar);
    resetMultiBar();
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { computeTradingState, simulateMultiBarBacktest, SAMPLE_BARS };
}


