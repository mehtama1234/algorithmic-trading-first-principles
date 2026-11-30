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

if (typeof module !== "undefined" && module.exports) {
  module.exports = { computeTradingState };
}


