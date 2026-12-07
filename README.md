# RF: Rise/Fall council bot for Deriv

RF trades Deriv **Rise/Fall** contracts (CALL/PUT). It is built on QE's infrastructure: the Deriv connection, trade journal, staking ladder, daily target and stop-loss, settlement watchdog, restart safety, shadow mode and health endpoint. QE's strategy is replaced by a **council of mathematical models** that decides the direction, an **advanced Monte Carlo** that decides how long the trade runs, and a **reinforcement-learning agent** that learns from every trade's reward or loss.

## How one decision is made

At every 1-minute close, for each symbol, while no contract is open:

1. **The council votes.** Twelve models and a "no-edge" baseline each lean RISE or FALL for 1, 2, ... 10 minutes. Each model's vote is weighted by how well it has scored recently.
2. **The rule: agreement.** A length qualifies when **more than 65%** of the model weight (`COUNCIL_MIN_AGREEMENT`) agrees on a side. The side with the most qualifying agreement is traded. Probabilities are computed and shown in `/stats`, but **never** gate a trade.
3. **The Monte Carlo picks the length.** Among the qualifying lengths, it simulates 20,000 paths and picks the one where the chosen side wins most often. A shorter length wins a near-tie. It has no minimum: it only ranks.
4. **The reward agent.** It keeps the Monte Carlo's length, or switches to one with a proven better record in this situation (symbol × agreement band).
5. **Deriv quote.** The bot gets a real CALL/PUT price and refuses anything paying below `MIN_PAYOUT_MULTIPLIER` (1.5×).
6. **The agent's veto.** It takes the trade unless its **own trade record** in this situation and length (at least 10 trades) loses money at that payout. Until it has that evidence, it always takes.
7. **Stake and buy.** The stake comes from the staking ladder. In shadow mode the bot only logs and settles the trade against the real market, without buying.

## The council: what each model is and why it's there

The models are chosen to disagree in useful ways: some follow trends, some bet on reversals, some detect regime changes, some learn. Whichever kind is working in the current market gets the weight.

| # | Model | What it does | Why it's on the council |
|---|---|---|---|
| 1 | **GBM drift (Bayesian)** | Geometric Brownian motion, the standard model of price, with a drift estimated from recent returns and pulled toward zero when the evidence is thin. P(rise) = N(μ·d / σ(d)). | The textbook baseline for "is there a push, and how strong". The shrinkage stops it overreacting to noise. |
| 2 | **Time-series momentum** | The average of the past 5, 15, 30 and 60-minute moves, each in its own standard deviations. | The most widely documented effect in markets: trends tend to continue. The council learns whether it means "continue" or "reverse" here. |
| 3 | **Ornstein–Uhlenbeck reversion** | Measures how far price sits from its 30-minute average and how fast such gaps have been closing (φ re-estimated every 15 min). Expected move = (φ^d − 1) × gap. | The standard mean-reversion model, the counterweight to momentum. |
| 4 | **Hidden Markov regimes** | Three hidden market states (bull / bear / flat), each with its own drift and volatility. Refitted every 6 hours on 2 days of data (Baum–Welch). Every minute it works out which state the market is in now. | Deriv's Bull/Bear Market indices are built around market phases. This model is designed to find them and forecast how long they last. |
| 5 | **Bayesian changepoint** | Adams–MacKay online changepoint detection: tracks the probability of every possible "time since the last regime change" and the drift inside each. | Catches a new trend within minutes of a switch, faster than any fixed-window average. |
| 6 | **Kalman trend** | Kalman filter on a hidden level plus a hidden slope. Forecast = slope × d, with the slope's own uncertainty included. | The optimal way to pull a smooth trend out of noisy prices. |
| 7 | **AR(5) autoregression** | Predicts the next minutes from the last five 1-minute returns (Yule–Walker, refitted every 15 min). | The classic statistical test of "does the recent past predict the next move". |
| 8 | **RSI(14)** | Wilder's Relative Strength Index, read as overbought or oversold. | The most used trader oscillator. The council learns whether "oversold" leads to rises on these indices. |
| 9 | **Bollinger bands** | How many band-widths price sits from its 20-minute average. | Volatility-adjusted stretch from the mean: a second, faster reversion signal. |
| 10 | **MACD** | MACD(12, 26, 9) histogram, scaled by volatility. | The standard trend-acceleration indicator: whether momentum is building or fading. |
| 11 | **Hurst / variance-ratio switch** | Measures from the last 4 hours whether moves have been persisting (Hurst > 0.5) or reversing (< 0.5), then follows or fades the last 5 minutes accordingly. | Decides which family should be in charge (momentum or reversion) from the market's own behaviour. |
| 12 | **Logistic learner (ML)** | Online logistic regression, one per length, on the other models' readings. Retrained every time one of its predictions settles. | Learns combinations the single models miss, e.g. "momentum is up and RSI isn't stretched". |
| 13 | **No-edge baseline** | Always says 50%. | The council's anchor. If every model has been worse than "no idea", the baseline takes the weight and the bot stays out. |

**Shared volatility model:** GARCH(1,1) with variance targeting. Every forecast is expressed in units of the forecast volatility over the contract, so a 1-minute and a 10-minute call are on the same scale.

## The two learning loops (rewards and punishments)

**Loop 1, every minute, from the market.** Every model's forecast for every length is settled once its time has passed, at about 120 settlements a minute per symbol.
- **Weights (Hedge / multiplicative weights):** w = exp(−recent log-loss). A model whose probabilities were sharp and right gains weight (reward); one that was confident and wrong loses it (punishment). Old results fade (4-hour half-life).
- **Calibrators:** an online least-squares fit, per model and length, of what actually happened against what the model said. It learns how much each signal is worth, and in which direction. Indicator models start with zero trust and must earn it.
- **Self-trust (information only):** the council also scores its own pooled calls and reports, per length, how much of its forecast has held up. It is shown in `/stats` and never blocks a trade.
- **Logistic learner:** retrained by stochastic gradient descent on every settled prediction.

**Loop 2, every trade, from the money (reinforcement learning).** A contextual multi-armed bandit.
- **Situation:** symbol × agreement band (65–75%, 75–85%, 85%+).
- **Arms:** the contract lengths.
- **Learning:** each settled trade is a reward (profit) or a punishment (lost stake) for that situation and length.
- **Innocent until proven guilty:** no model probability feeds the agent, only its own results. With fewer than 10 trades of evidence it always takes the trade. After that, it skips only if its record there loses money at the real payout.
- **Exploration:** a punished situation is still retried now and then (Thompson sampling), so it can recover when the market changes. The agent switches length only when another one has a proven better record.
- **Restarts:** the agent rebuilds its memory from the trade journal at every startup, so learning is never lost. The council retrains on about 3.5 days of candles in about 16 seconds.

## The Monte Carlo (duration choice)

The simulation runs 20,000 paths at tick resolution (30 steps a minute on a 2-second index) for 10 minutes. Each path includes:
- **The council's drift,** turned into an expected move per minute.
- **Drift uncertainty:** each path scales the drift by a random factor ~ N(1, 0.5²), so paths where the edge is weaker or absent are part of the estimate.
- **GARCH volatility** that evolves along each path, so a quiet market can wake up mid-contract.
- **Fat tails:** Student-t shocks fitted from the last day's kurtosis.
- **Regime switching:** paths start in a regime drawn from the hidden Markov model's current probabilities and switch by its transition matrix, with each regime's volatility.

The win rate is counted at every length from 1 to 10 on the same paths. The best length is chosen, and shorter wins near-ties.

## Deploy on Railway

1. Push this folder to its own GitHub repo, and create a **new Railway service** from it.
2. Set the variables. The connection, database and staking variables use the same names as QE:

| Variable | Suggested | Notes |
|---|---|---|
| `DERIV_API_TOKEN`, `DERIV_APP_ID`, `DERIV_ACCOUNT_MODE` | as QE | |
| `DATABASE_URL` | as QE | |
| `DB_SCHEMA` | `rf` | default; keeps RF's journal apart from QE's |
| `SHADOW_MODE` | `true` | **default true**: decides and settles against the real market, never buys |
| `SYMBOLS` | `RDBULL,RDBEAR` | default |
| `DURATIONS` | `1-10` | lengths the bot may choose |
| `STAKING_MODE`, `FIRST_STAKE`, `MARTINGALE_*`, `STAKING_*_STAKE` | your ladder | default first stake is 1.0 |
| `TARGET_PROFIT`, `STOP_LOSS` | your limits | daily, UTC |

Optional tuning:

| Variable | Default | Effect |
|---|---|---|
| `COUNCIL_MIN_AGREEMENT` | 0.65 | THE rule: trade when more than this share of model weight agrees |
| `MC_PATHS` | 20000 | simulation size |
| `MC_DRIFT_UNCERTAINTY` | 0.5 | how much the simulation doubts the council's drift |
| `MIN_PAYOUT_MULTIPLIER` | 1.5 | refuse quotes paying less |
| `TRADE_COOLDOWN_SECONDS` | 0 | rest after each trade |
| `COUNCIL_HISTORY_MINUTES` | 5000 | warm-up history (Deriv's maximum) |
| `MAX_DAILY_EXPOSURE` | 0 | total stake cap per UTC day (0 = none) |

## What to look for

**Startup:**
- `STRATEGY: Rise/Fall on ['RDBULL', 'RDBEAR'] ...`
- `RDBULL: council trained on 5000 minutes in 8s | ... | regime now: ... | loudest at 5m: ...`
- `REWARD AGENT: rebuilt from N settled trades`
- `BOT READY -- the council decides at every 1-minute close`

**Each trade:**
- `COUNCIL RISE: 78% of model weight agrees (lengths agreed: 3,4,5,6) | MONTE CARLO 20000 paths: 3m:0.53 4m:0.54 ... -> 5m | AGENT TAKES THE MONTE CARLO LENGTH -> 5m | AGENT TAKES IT (learning: 0/10 trades of evidence for 5m here) | payout 1.95x stake 0.35`
- `SHADOW TRADE RISE 9m` or `TRADE EXECUTED RISE 9m`
- `SETTLED (...): WIN pnl=+0.33 | agent rewarded for 5m in 'RDBULL|agree 75-85%'`

**While waiting:** `WAITING: AGREEMENT 61% (needs more than 65%; best FALL 3m)` or `AGENT SKIPS ...`

**`/stats`** on the service URL shows:
- results (shadow and executed: win rate, predicted, implied, P&L);
- per symbol: every model's current weight, view and recent hit rate, the lean and agreement for each length, the current regime (probabilities shown for information only);
- the reward agent's record per situation and length.

## Files

```
run.py                        main loop, settlement, shadow resolution, health, stats
app/council/models.py         the 12 models
app/council/volatility.py     GARCH(1,1) volatility
app/council/council.py        weighting, calibration, pooling, verdict
app/council/montecarlo.py     duration selection
app/council/agent.py          reinforcement-learning reward agent
app/strategy/rf_engine.py     one decision: council -> Monte Carlo -> agent -> quote
app/strategy/staking.py       staking ladder (from QE)
app/strategy/risk.py          session limits, exposure (from QE)
app/deriv/client.py           Deriv API (from QE, plus Rise/Fall proposals)
app/data/storage.py           journal (from QE, plus RF columns)
tests/                        43 tests: council, Monte Carlo, agent, full bot flow
```

Run the tests with `pip install -r requirements.txt && pytest -q`.
