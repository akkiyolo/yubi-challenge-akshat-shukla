"""Simulation engine: the daily loop.

One simulated day t:
  1. mark every account to market at today's close
  2. book scheduled cash flows: contributions credited, withdrawal requests registered
  3. GATE: evaluate yesterday's proposals against today's prices -> ApprovedOrderBatch
  4. EXECUTE the approved batch (sells, then buys) with slippage and fees
  5. pay pending withdrawals from cash (authorised by the gate module, never > cash)
  6. INVARIANTS: re-validate every account; any violation halts the run
  7. AGENTS decide on data up to t; their proposals wait for day t+1's gate
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from src.agents.messages import AccountView, OrderProposal, TargetAllocation, frozen_array
from src.agents.rogue import RogueAgent
from src.clients.profile import ClientSpec
from src.compliance import gate
from src.config import AppConfig, ScenarioConfig
from src.execution.executor import Executor
from src.invariants.checker import AccountSnapshot, InvariantChecker, InvariantStats
from src.ledger.events import CashFlowEvent, Event, GateDecisionEvent, ProposalEvent
from src.ledger.ledger import Ledger
from src.market.costs import CostModel
from src.market.data import MarketData
from src.market.view import MarketSnapshot, MarketView
from src.simulation.orchestrator import Orchestrator

FloatArray = npt.NDArray[np.float64]


@dataclass
class GateStats:
    proposals: int = 0
    orders: int = 0
    by_status: Counter[str] = field(default_factory=Counter)
    by_reason: Counter[str] = field(default_factory=Counter)
    by_source_status: Counter[str] = field(default_factory=Counter)
    rule_checks: int = 0
    latencies_ns: list[int] = field(default_factory=list)


@dataclass
class RunResult:
    scenario: str
    seed: int
    market: MarketData
    specs: list[ClientSpec]
    nav: FloatArray  # [days, A] end-of-day NAV
    flows: FloatArray  # [days, A] contributions - withdrawals paid
    costs: FloatArray  # [days, A]
    traded: FloatArray  # [days, A] gross traded notional
    class_values: FloatArray  # [days, n_classes] aggregate value per asset class (+cash last)
    class_names: list[str]
    gate: GateStats
    invariants: InvariantStats
    first_targets: dict[str, TargetAllocation]
    ledger: Ledger
    wall_seconds: float
    decisions: int
    target_recomputations: int

    @property
    def account_ids(self) -> list[str]:
        return [s.client_id for s in self.specs]


class Simulation:
    def __init__(
        self,
        cfg: AppConfig,
        market: MarketData,
        specs: list[ClientSpec],
        scenario_name: str,
        scenario: ScenarioConfig,
        seed: int,
        rogue_rng: np.random.Generator | None = None,
    ) -> None:
        self.cfg = cfg
        self.market = market
        self.specs = specs
        self.scenario_name = scenario_name
        self.seed = seed
        self.costs = CostModel.from_bps(cfg.costs.fee_bps, cfg.costs.slippage_bps)
        ids = [s.client_id for s in specs]
        self.ledger = Ledger(ids, market.asset_ids)
        self.executor = Executor(self.ledger, self.costs)
        self.checker = InvariantChecker(market.assets, cfg.rules)
        rogue = None
        if scenario.rogue_orders_per_day > 0:
            rng = rogue_rng if rogue_rng is not None else np.random.default_rng(seed)
            rogue = RogueAgent(market.assets, rng)
            rogue_rng = rng
        self.orch = Orchestrator(
            cfg, market.assets, self.costs, rogue, scenario.rogue_orders_per_day, rogue_rng
        )
        self.gate_stats = GateStats()

    def run(self) -> RunResult:
        t0 = time.perf_counter()
        mk, cfg, led = self.market, self.cfg, self.ledger
        days, n_acc = mk.sim_days, len(self.specs)
        classes = sorted({a.asset_class for a in mk.assets})
        cls_idx = np.array([classes.index(a.asset_class) for a in mk.assets])
        nav = np.zeros((days, n_acc))
        flows = np.zeros((days, n_acc))
        costs = np.zeros((days, n_acc))
        traded = np.zeros((days, n_acc))
        class_values = np.zeros((days, len(classes) + 1))
        twr = np.ones(n_acc)
        prev_nav = np.zeros(n_acc)
        queued: dict[str, list[OrderProposal]] = {}
        acc_pos = {s.client_id: k for k, s in enumerate(self.specs)}

        for d in range(days):
            snap = MarketSnapshot.from_data(mk, d)
            prices = np.asarray(snap.prices)
            row = mk.row(d)
            prev_prices = np.asarray(mk.prices[row - 1]) if row > 0 else prices
            tradable = np.asarray(snap.tradable)
            ev_start = len(led)
            before = {
                s.client_id: AccountSnapshot(
                    led.state(s.client_id).cash, led.state(s.client_id).holdings.copy()
                )
                for s in self.specs
            }

            # 2. cash flows and withdrawal requests
            for s in self.specs:
                acc = s.client_id
                if d == 0 and s.profile.initial_cash > 0:
                    led.append(CashFlowEvent(d, acc, "contribution", s.profile.initial_cash))
                for cf in s.cashflows_on(d):
                    st = led.state(acc)
                    if cf.kind == "contribution":
                        if not st.redeem_all:
                            led.append(
                                CashFlowEvent(d, acc, "contribution", float(cf.amount or 0.0))
                            )
                    elif cf.kind == "full_redemption":
                        if not st.redeem_all:
                            led.append(CashFlowEvent(d, acc, "redemption_requested", 0.0))
                    else:
                        cur = st.nav(prices)
                        amt = (
                            float(cf.amount)
                            if cf.amount is not None
                            else float(cf.pct or 0.0) * cur
                        )
                        amt = min(amt, max(0.0, cur - st.pending_withdrawal))
                        if amt > 0 and not st.redeem_all:
                            led.append(CashFlowEvent(d, acc, "withdrawal_requested", amt))

            # 3-4. gate + execution of yesterday's proposals
            for acc, props in queued.items():
                prof = self.specs[acc_pos[acc]].profile_at(d)
                orders = [o for p in props for o in p.orders]
                state = gate.PortfolioState.of(led.state(acc), d)
                t_g = time.perf_counter_ns()
                decision = gate.evaluate(orders, state, prof, snap, cfg.rules, self.costs)
                self.gate_stats.latencies_ns.append(time.perf_counter_ns() - t_g)
                self._log_decisions(d, acc, decision)
                self.executor.execute(decision.approved, snap)
            queued = {}

            # 5. withdrawals paid from cash
            for s in self.specs:
                st = led.state(s.client_id)
                if st.pending_withdrawal > 0 or st.redeem_all:
                    amt = gate.authorize_withdrawal(gate.PortfolioState.of(st, d))
                    if amt > 0:
                        led.append(CashFlowEvent(d, s.client_id, "withdrawal_paid", amt))

            # 6. invariants + bookkeeping
            today: dict[str, list[Event]] = defaultdict(list)
            for ev in led.events(ev_start):
                today[ev.account_id].append(ev)
            agg = np.zeros(len(classes) + 1)
            for k, s in enumerate(self.specs):
                acc = s.client_id
                st = led.state(acc)
                evs = today.get(acc, [])
                self.checker.check_account_day(
                    d,
                    acc,
                    s.profile_at(d),
                    before[acc],
                    AccountSnapshot(st.cash, st.holdings),
                    prev_prices,
                    prices,
                    tradable,
                    evs,
                )
                v = st.holdings * prices
                nav[d, k] = st.cash + float(v.sum())
                for e in evs:
                    if isinstance(e, CashFlowEvent):
                        if e.kind == "contribution":
                            flows[d, k] += e.amount
                        elif e.kind == "withdrawal_paid":
                            flows[d, k] -= e.amount
                    elif e.type == "fill":
                        costs[d, k] += e.cost
                        traded[d, k] += e.quantity * e.fill_price
                if prev_nav[k] > 1e-9:
                    twr[k] *= (nav[d, k] - flows[d, k]) / prev_nav[k]
                prev_nav[k] = nav[d, k]
                np.add.at(agg, cls_idx, v)
                agg[-1] += st.cash
            class_values[d] = agg

            # 7. agents decide for tomorrow
            if d < days - 1:
                view = MarketView(mk, d)
                accounts = []
                for k, s in enumerate(self.specs):
                    st = led.state(s.client_id)
                    accounts.append(
                        (
                            AccountView(
                                account_id=s.client_id,
                                day=d,
                                cash=st.cash,
                                holdings=frozen_array(st.holdings),
                                prices=frozen_array(prices),
                                nav=float(nav[d, k]),
                                pending_withdrawal=float(st.pending_withdrawal),
                                redeem_all=st.redeem_all,
                                twr_index=float(twr[k]),
                                last_sell_day=MappingProxyType(dict(st.last_sell_day)),
                            ),
                            s.profile_at(d),
                        )
                    )
                for prop in self.orch.decide(view, accounts):
                    led.append(ProposalEvent(d, prop.account_id, prop.source, len(prop.orders)))
                    queued.setdefault(prop.account_id, []).append(prop)
                    self.gate_stats.proposals += 1

        return RunResult(
            scenario=self.scenario_name,
            seed=self.seed,
            market=mk,
            specs=self.specs,
            nav=nav,
            flows=flows,
            costs=costs,
            traded=traded,
            class_values=class_values,
            class_names=classes + ["uninvested_cash"],
            gate=self.gate_stats,
            invariants=self.checker.stats,
            first_targets=dict(self.orch.first_targets),
            ledger=led,
            wall_seconds=time.perf_counter() - t0,
            decisions=self.orch.decisions,
            target_recomputations=self.orch.target_recomputations,
        )

    def _log_decisions(self, day: int, acc: str, decision: gate.GateDecision) -> None:
        gs = self.gate_stats
        gs.rule_checks += decision.checks
        for dcs in decision.decisions:
            o = dcs.order
            src = str(getattr(o, "source", "unknown"))
            gs.orders += 1
            gs.by_status[dcs.status] += 1
            gs.by_reason[str(dcs.reason)] += 1
            gs.by_source_status[f"{src}:{dcs.status}"] += 1
            qty = getattr(o, "quantity", float("nan"))
            self.ledger.append(
                GateDecisionEvent(
                    day=day,
                    account_id=acc,
                    asset_id=str(getattr(o, "asset_id", "?")),
                    side=str(getattr(o, "side", "?")),
                    requested_qty=float(qty) if isinstance(qty, (int, float)) else float("nan"),
                    approved_qty=dcs.approved_qty,
                    status=dcs.status,  # type: ignore[arg-type]
                    reason=str(dcs.reason),
                    source=src,
                )
            )
