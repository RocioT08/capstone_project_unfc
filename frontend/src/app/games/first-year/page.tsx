import Link from "next/link";
import { ArrowLeft, Gamepad2 } from "lucide-react";
import FirstYearGame from "@/components/learn/first-year/FirstYearGame";

export const metadata = {
  title: "My First Year in Canada — UNF Investor",
  description: "An interactive money game for newcomers to Canada.",
};

export default function FirstYearPage() {
  return (
    <div className="min-h-screen py-10 space-y-8 max-w-3xl mx-auto px-4">
      <Link
        href="/games"
        className="inline-flex items-center gap-2 text-sm text-gray-400 hover:text-green-400 transition-colors"
      >
        <ArrowLeft className="h-4 w-4" />
        All games
      </Link>

      <div className="space-y-3">
        <div className="inline-flex items-center gap-2 rounded-full border border-green-400/30 bg-green-400/10 px-3 py-1 text-xs font-semibold text-green-400 uppercase tracking-widest">
          <Gamepad2 className="h-3.5 w-3.5" />
          Game 1
        </div>
        <h1 className="[font-family:var(--font-arcade)] text-xl sm:text-3xl leading-snug text-white">My First Year in Canada</h1>
        <p className="text-gray-300 text-lg leading-relaxed">
          Practise everything from the Learning Hub, from banking and credit to tax accounts and investing,
          by making real-life money decisions.
        </p>
      </div>

      <FirstYearGame />
    </div>
  );
}
