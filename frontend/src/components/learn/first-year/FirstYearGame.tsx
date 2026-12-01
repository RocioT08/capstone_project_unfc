"use client";

import { useState } from "react";
import Link from "next/link";
import {
  Wallet,
  PiggyBank,
  TrendingUp,
  CreditCard,
  Star,
  ArrowRight,
  RotateCcw,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Plane,
} from "lucide-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import {
  getScenario,
  Choice,
  Effect,
  InvestStyle,
  Tone,
  STARTING_CASH,
  MONTHLY_SURPLUS,
  MONTHLY_DEBT_RATE,
  MONTHLY_SAVINGS_RATE,
  TOTAL_MONTHS,
} from "./scenarios";

// ─── Game state ──────────────────────────────────────────────────────────────

interface Finances {
  cash: number;
  savings: number;
  investments: number;
  debt: number;
  credit: number | null; // null = no credit history yet
  hasCard: boolean;
  investStyle: InvestStyle;
  monthlyCost: number;
}

interface Decision {
  month: number;
  title: string;
  choice: string;
  tone: Tone;
  lesson: string;
}

const INITIAL: Finances = {
  cash: STARTING_CASH,
  savings: 0,
  investments: 0,
  debt: 0,
  credit: null,
  hasCard: false,
  investStyle: "none",
  monthlyCost: 0,
};

const netWorth = (f: Finances) => f.cash + f.savings + f.investments - f.debt;
const clampCredit = (n: number) => Math.max(300, Math.min(900, Math.round(n)));
const money = (n: number) =>
  `${n < 0 ? "-" : ""}$${Math.abs(Math.round(n)).toLocaleString("en-CA")}`;

/** If cash goes negative, the shortfall becomes debt (overdraft). */
function coverOverdraft(f: Finances): Finances {
  if (f.cash >= 0) return f;
  return { ...f, debt: f.debt - f.cash, cash: 0 };
}

function applyEffect(f: Finances, e: Effect): Finances {
  const next = { ...f };
  if (e.sellAll) {
    next.cash += next.investments;
    next.investments = 0;
  }
  if (e.payFromSavings) {
    const fromSavings = Math.min(next.savings, e.payFromSavings);
    next.savings -= fromSavings;
    next.cash -= e.payFromSavings - fromSavings;
  }
  next.cash += e.cash ?? 0;
  next.savings += e.savings ?? 0;
  next.investments += e.investments ?? 0;
  next.debt += e.debt ?? 0;
  next.monthlyCost += e.monthlyCost ?? 0;
  if (e.hasCard !== undefined) next.hasCard = e.hasCard;
  if (e.investStyle !== undefined) next.investStyle = e.investStyle;
  if (e.setCredit !== undefined && next.credit === null) next.credit = e.setCredit;
  else if (e.credit && next.credit !== null) next.credit = clampCredit(next.credit + e.credit);
  return coverOverdraft(next);
}

/** Random monthly market return. A single stock swings far more than an ETF. */
function marketReturn(style: InvestStyle, monthIndex: number): number {
  const recovery = monthIndex >= 8 ? 0.02 : 0; // market recovers after the Month 8 drop
  if (style === "etf") return -0.02 + Math.random() * 0.05 + recovery;
  if (style === "stock") return -0.12 + Math.random() * 0.24 + recovery;
  return 0;
}

/** End of month: income, interest, market moves, credit history grows. */
function endOfMonth(f: Finances, monthIndex: number): Finances {
  const next = { ...f };
  next.cash += MONTHLY_SURPLUS - next.monthlyCost;
  next.savings = Math.round(next.savings * (1 + MONTHLY_SAVINGS_RATE));
  next.debt = Math.round(next.debt * (1 + MONTHLY_DEBT_RATE));
  next.investments = Math.round(next.investments * (1 + marketReturn(next.investStyle, monthIndex)));
  if (next.hasCard && next.credit !== null) next.credit = clampCredit(next.credit + 5);
  return coverOverdraft(next);
}

// ─── UI helpers ──────────────────────────────────────────────────────────────

const TONE_STYLES: Record<Tone, { box: string; iconColor: string; icon: typeof CheckCircle2; title: string }> = {
  good: { box: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300", iconColor: "text-emerald-400", icon: CheckCircle2, title: "Smart move!" },
  ok: { box: "border-amber-500/40 bg-amber-500/10 text-amber-300", iconColor: "text-amber-400", icon: AlertTriangle, title: "Not bad, but…" },
  bad: { box: "border-red-500/40 bg-red-500/10 text-red-300", iconColor: "text-red-400", icon: XCircle, title: "Ouch, careful!" },
};

const TONE_POINTS: Record<Tone, number> = { good: 2, ok: 1, bad: 0 };

// Arcade look (fonts are loaded in app/games/layout.tsx).
const ARCADE = "[font-family:var(--font-arcade)]";
const ARCADE_BTN = `${ARCADE} inline-flex items-center gap-2 rounded-md border-2 border-black px-5 py-3 text-[11px] uppercase tracking-wider text-black shadow-[4px_4px_0_0_#000] active:translate-x-[3px] active:translate-y-[3px] active:shadow-[1px_1px_0_0_#000] transition-all`;

function StatTile({
  icon: Icon,
  label,
  value,
  delta,
  color,
  higherIsWorse = false,
}: {
  icon: typeof Wallet;
  label: string;
  value: string;
  delta?: number;
  color: string;
  higherIsWorse?: boolean;
}) {
  const improved = delta !== undefined && (higherIsWorse ? delta < 0 : delta > 0);
  return (
    <div className="rounded-md border-2 border-white/15 bg-black/40 px-3 py-2.5 min-w-0">
      <div className="flex items-center gap-1.5 text-xs uppercase tracking-wider text-gray-400">
        <Icon className={`h-3.5 w-3.5 ${color}`} />
        {label}
      </div>
      <p className="text-white font-bold text-lg mt-0.5 truncate">{value}</p>
      {delta !== undefined && delta !== 0 && (
        <p className={`text-xs font-semibold ${improved ? "text-emerald-400" : "text-red-400"}`}>
          {delta > 0 ? "+" : ""}
          {label === "Credit" ? delta : money(delta)}
        </p>
      )}
    </div>
  );
}

// ─── Main component ──────────────────────────────────────────────────────────

type Phase = "intro" | "playing" | "done";

export default function FirstYearGame() {
  const [phase, setPhase] = useState<Phase>("intro");
  const [monthIndex, setMonthIndex] = useState(0);
  const [finances, setFinances] = useState<Finances>(INITIAL);
  const [before, setBefore] = useState<Finances | null>(null); // snapshot to show deltas
  const [picked, setPicked] = useState<Choice | null>(null);
  const [decisions, setDecisions] = useState<Decision[]>([]);
  const [history, setHistory] = useState([{ month: "Start", netWorth: STARTING_CASH }]);

  const scenario = getScenario(monthIndex, finances.hasCard);

  function start() {
    setPhase("playing");
    setMonthIndex(0);
    setFinances(INITIAL);
    setBefore(null);
    setPicked(null);
    setDecisions([]);
    setHistory([{ month: "Start", netWorth: STARTING_CASH }]);
  }

  function choose(choice: Choice) {
    if (picked) return;
    setBefore(finances);
    setPicked(choice);
    setFinances(applyEffect(finances, choice.effect));
    setDecisions((d) => [
      ...d,
      { month: monthIndex + 1, title: scenario.title, choice: choice.label, tone: choice.tone, lesson: choice.lesson },
    ]);
  }

  function nextMonth() {
    let next = endOfMonth(finances, monthIndex);
    setHistory((h) => [...h, { month: `M${monthIndex + 1}`, netWorth: netWorth(next) }]);

    if (monthIndex + 1 >= TOTAL_MONTHS) {
      setFinances(next);
      setPhase("done");
      return;
    }

    const upcoming = getScenario(monthIndex + 1, next.hasCard);
    if (upcoming.marketShock) {
      next = { ...next, investments: Math.round(next.investments * (1 + upcoming.marketShock)) };
    }
    setBefore(null);
    setPicked(null);
    setFinances(next);
    setMonthIndex(monthIndex + 1);
  }

  // ── Intro ──
  if (phase === "intro") {
    return (
      <div className="rounded-2xl border border-green-400/20 bg-gradient-to-br from-emerald-900/20 to-violet-900/20 p-8 text-center space-y-5">
        <Plane className="h-12 w-12 text-green-400 mx-auto" />
        <h2 className={`${ARCADE} text-base sm:text-lg leading-relaxed text-white`}>You just landed in Canada with $3,000</h2>
        <p className="text-gray-400 max-w-xl mx-auto">
          Play through your first 12 months. Each month brings a real-life money decision.
          After rent and groceries you keep about <span className="text-white font-semibold">$500 a month</span>.
          Build savings, avoid debt, and start your credit history.
        </p>
        <div className="flex flex-wrap justify-center gap-2 text-xs text-gray-400">
          <span className="rounded-full border border-white/10 px-3 py-1">🕹️ 12 decisions</span>
          <span className="rounded-full border border-white/10 px-3 py-1">⏱️ About 5 minutes</span>
          <span className="rounded-full border border-white/10 px-3 py-1">🎲 Different every time</span>
        </div>
        <button onClick={start} className={`${ARCADE_BTN} bg-green-400 hover:bg-green-300`}>
          Press start
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    );
  }

  const delta = (key: "cash" | "savings" | "investments" | "debt") =>
    before ? finances[key] - before[key] : undefined;
  const creditDelta =
    before && finances.credit !== null && before.credit !== null ? finances.credit - before.credit : undefined;

  const stats = (
    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
      <StatTile icon={Wallet} label="Cash" value={money(finances.cash)} delta={delta("cash")} color="text-sky-400" />
      <StatTile icon={PiggyBank} label="Savings" value={money(finances.savings)} delta={delta("savings")} color="text-emerald-400" />
      <StatTile icon={TrendingUp} label="Investments" value={money(finances.investments)} delta={delta("investments")} color="text-violet-400" />
      <StatTile icon={CreditCard} label="Debt" value={money(finances.debt)} delta={delta("debt")} color="text-red-400" higherIsWorse />
      <StatTile
        icon={Star}
        label="Credit"
        value={finances.credit === null ? "No history" : String(finances.credit)}
        delta={creditDelta}
        color="text-amber-400"
      />
    </div>
  );

  // ── End screen ──
  if (phase === "done") {
    const points = decisions.reduce((sum, d) => sum + TONE_POINTS[d.tone], 0);
    const maxPoints = TOTAL_MONTHS * 2;
    const grade =
      points >= 20
        ? { emoji: "🏆", title: "Savvy Newcomer", text: "You made strong choices all year. You're ready to grow your wealth in Canada." }
        : points >= 14
        ? { emoji: "🚀", title: "On the Right Track", text: "Good instincts! Review the lessons below to level up." }
        : { emoji: "🌱", title: "Learning the Ropes", text: "Every expert started here. Explore the modules and try again." };
    const worth = netWorth(finances);

    return (
      <div className="space-y-6">
        <div className="rounded-2xl border border-green-400/20 bg-gradient-to-br from-emerald-900/20 to-violet-900/20 p-8 text-center space-y-3">
          <div className="text-5xl">{grade.emoji}</div>
          <h2 className={`${ARCADE} text-lg sm:text-2xl leading-relaxed text-white`}>{grade.title}</h2>
          <p className="text-gray-400">{grade.text}</p>
          <div className="flex flex-wrap justify-center gap-6 pt-2">
            <div>
              <p className="text-xs uppercase tracking-wider text-gray-500">Net worth</p>
              <p className={`text-2xl font-bold ${worth >= STARTING_CASH ? "text-emerald-400" : "text-red-400"}`}>{money(worth)}</p>
            </div>
            <div>
              <p className="text-xs uppercase tracking-wider text-gray-500">Credit score</p>
              <p className="text-2xl font-bold text-amber-400">{finances.credit ?? "None"}</p>
            </div>
            <div>
              <p className="text-xs uppercase tracking-wider text-gray-500">Decision score</p>
              <p className="text-2xl font-bold text-green-400">
                {points}/{maxPoints}
              </p>
            </div>
          </div>
        </div>

        {stats}

        <div className="rounded-2xl border border-white/10 bg-white/3 p-5">
          <h3 className="text-white font-semibold mb-3">Net worth over the year</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history} margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
                <XAxis dataKey="month" stroke="#6b7280" fontSize={12} />
                <YAxis stroke="#6b7280" fontSize={12} tickFormatter={(v) => `$${(v / 1000).toFixed(1)}k`} width={50} />
                <Tooltip
                  formatter={(v) => [money(Number(v)), "Net worth"]}
                  contentStyle={{ background: "#0f172a", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
                  labelStyle={{ color: "#9ca3af" }}
                />
                <Line type="monotone" dataKey="netWorth" stroke="#4ade80" strokeWidth={2.5} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-white/10 bg-white/3 p-5 space-y-3">
          <h3 className="text-white font-semibold">Your decisions and lessons</h3>
          {decisions.map((d) => {
            const T = TONE_STYLES[d.tone];
            return (
              <div key={d.month} className="flex items-start gap-3 text-sm">
                <T.icon className={`h-4 w-4 mt-0.5 shrink-0 ${T.iconColor}`} />
                <div>
                  <p className="text-white">
                    <span className="text-gray-500 mr-1">Month {d.month}:</span>
                    {d.choice}
                  </p>
                  <p className="text-gray-400 text-xs leading-relaxed">{d.lesson}</p>
                </div>
              </div>
            );
          })}
        </div>

        <div className="flex flex-wrap justify-center gap-3">
          <button onClick={start} className={`${ARCADE_BTN} bg-green-400 hover:bg-green-300`}>
            <RotateCcw className="h-4 w-4" />
            Play again
          </button>
          <Link href="/learn" className={`${ARCADE_BTN} bg-white hover:bg-gray-200`}>
            Learning Hub
          </Link>
        </div>
      </div>
    );
  }

  // ── Playing ──
  const feedback = picked ? TONE_STYLES[picked.tone] : null;

  return (
    <div className="space-y-5">
      {/* Progress */}
      <div className="space-y-1.5">
        <div className="flex justify-between text-sm font-semibold text-gray-300">
          <span>
            Month {monthIndex + 1}/{TOTAL_MONTHS}
          </span>
          <span>Net worth {money(netWorth(finances))}</span>
        </div>
        <div className="h-3 rounded-sm border-2 border-white/20 bg-black/40 overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-emerald-400 to-violet-500 transition-all duration-500"
            style={{ width: `${((monthIndex + (picked ? 1 : 0)) / TOTAL_MONTHS) * 100}%` }}
          />
        </div>
      </div>

      {stats}

      {/* Scenario */}
      <div className="rounded-2xl border border-white/10 bg-white/3 p-6 space-y-4">
        <div className="flex items-start gap-4">
          <div className="text-4xl">{scenario.emoji}</div>
          <div className="space-y-1">
            <h2 className="text-xl font-bold text-white">{scenario.title}</h2>
            <p className="text-gray-300">{scenario.description}</p>
          </div>
        </div>

        <div className="grid gap-2">
          {scenario.choices.map((c) => {
            const isPicked = picked === c;
            let style = "rounded-md border-2 px-4 py-3 text-left transition-all ";
            if (!picked) style += "border-white/15 bg-black/30 text-gray-100 hover:border-green-400 hover:bg-green-400/10 hover:translate-x-1 before:content-['▶_'] before:text-green-400 before:opacity-0 hover:before:opacity-100";
            else if (isPicked) style += TONE_STYLES[c.tone].box + " font-semibold";
            else style += "border-white/5 text-gray-600";
            return (
              <button key={c.label} disabled={!!picked} onClick={() => choose(c)} className={style}>
                {c.label}
              </button>
            );
          })}
        </div>

        {picked && feedback && (
          <div className={`rounded-xl border p-4 space-y-2 ${feedback.box}`}>
            <div className={`${ARCADE} flex items-center gap-2 text-xs`}>
              <feedback.icon className="h-4 w-4" />
              {feedback.title}
            </div>
            <p className="text-gray-100 leading-relaxed">{picked.lesson}</p>
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <Link href={scenario.module.href} target="_blank" className="text-xs underline underline-offset-2 opacity-80 hover:opacity-100">
                Learn more: {scenario.module.label}
              </Link>
              <button onClick={nextMonth} className={`${ARCADE_BTN} bg-green-400 hover:bg-green-300`}>
                {monthIndex + 1 >= TOTAL_MONTHS ? "See my results" : "Next month"}
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>
          </div>
        )}
      </div>

      <p className="text-center text-xs text-gray-600">
        Educational simulation with simplified, example numbers. Not financial advice.
      </p>
    </div>
  );
}
