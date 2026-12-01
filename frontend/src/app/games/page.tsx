import Link from "next/link";
import { ArrowRight, Gamepad2, Lock } from "lucide-react";

export const metadata = {
  title: "Games — UNF Investor",
  description: "Learn money skills by playing short interactive games.",
};

const games = [
  {
    emoji: "✈️",
    title: "My First Year in Canada",
    description:
      "12 months, 12 money decisions. Open a bank account, build credit, survive surprise bills and a market crash.",
    tags: ["Banking", "Credit", "TFSA / FHSA", "Investing"],
    time: "About 5 min",
    href: "/games/first-year",
  },
];

export default function GamesPage() {
  return (
    <div className="min-h-[80vh] py-12 space-y-10 max-w-4xl mx-auto px-4">
      <div className="text-center space-y-4 max-w-2xl mx-auto">
        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-400/30 bg-emerald-400/10 px-4 py-1.5 text-sm font-medium text-emerald-400">
          <Gamepad2 className="h-4 w-4" />
          Games
        </div>
        <h1 className="[font-family:var(--font-arcade)] text-2xl sm:text-4xl leading-snug text-white">
          Learn by{" "}
          <span className="bg-gradient-to-r from-emerald-400 to-green-400 bg-clip-text text-transparent">
            playing
          </span>
        </h1>
        <p className="text-lg text-gray-400">
          Short interactive games that put what you learned in the Learning Hub into practice.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {games.map((g) => (
          <Link
            key={g.href}
            href={g.href}
            className="group rounded-2xl border border-emerald-400/30 bg-gradient-to-br from-green-900/20 to-emerald-900/20 hover:border-emerald-400/60 transition-colors p-6 flex flex-col gap-4"
          >
            <div className="flex items-start justify-between">
              <div className="text-4xl">{g.emoji}</div>
              <span className="text-xs text-gray-400">{g.time}</span>
            </div>
            <div className="space-y-2 flex-1">
              <h2 className="text-xl font-bold text-white">{g.title}</h2>
              <p className="text-gray-300 leading-relaxed">{g.description}</p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {g.tags.map((t) => (
                <span key={t} className="rounded-full border border-white/10 px-2.5 py-0.5 text-[11px] text-gray-400">
                  {t}
                </span>
              ))}
            </div>
            <span className="[font-family:var(--font-arcade)] inline-flex items-center gap-2 text-[11px] text-emerald-400 animate-pulse group-hover:animate-none">
              ▶ Play now
              <ArrowRight className="h-4 w-4 group-hover:translate-x-1 transition-transform" />
            </span>
          </Link>
        ))}

        <div className="rounded-2xl border border-dashed border-white/10 bg-white/2 p-6 flex flex-col items-center justify-center gap-2 text-center min-h-[220px]">
          <Lock className="h-5 w-5 text-gray-600" />
          <p className="text-gray-500 font-semibold">More games coming soon</p>
        </div>
      </div>
    </div>
  );
}
