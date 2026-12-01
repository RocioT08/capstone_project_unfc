import { Press_Start_2P } from "next/font/google";

// Arcade font, loaded only for the /games section.
// Used for titles and buttons only (via --font-arcade); body text keeps the
// app's normal font so it stays easy to read.
const arcade = Press_Start_2P({ weight: "400", subsets: ["latin"], variable: "--font-arcade" });

export default function GamesLayout({ children }: { children: React.ReactNode }) {
  return <div className={arcade.variable}>{children}</div>;
}
