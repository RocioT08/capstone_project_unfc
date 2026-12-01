// Scenario data for the "My First Year in Canada" game.
// Each month presents one situation with 2–3 choices. A choice applies an
// effect to the player's finances and shows a short lesson.

export type InvestStyle = "none" | "etf" | "stock";
export type Tone = "good" | "ok" | "bad";

export interface Effect {
  cash?: number;
  savings?: number;
  investments?: number;
  debt?: number;
  /** Change to credit score (only applies once the player has a credit file). */
  credit?: number;
  /** Opens a credit file at this score if the player has none yet. */
  setCredit?: number;
  hasCard?: boolean;
  investStyle?: InvestStyle;
  /** Extra recurring monthly cost (e.g. an expensive phone plan). */
  monthlyCost?: number;
  /** Sell all investments and move the money to cash. */
  sellAll?: boolean;
  /** Pay this amount from savings first; any remainder comes from cash. */
  payFromSavings?: number;
}

export interface Choice {
  label: string;
  effect: Effect;
  tone: Tone;
  lesson: string;
}

export interface Module {
  label: string;
  href: string;
}

export interface Scenario {
  emoji: string;
  title: string;
  description: string;
  choices: Choice[];
  module: Module;
  /** Market move applied when this month starts (e.g. -0.15 for a 15% drop). */
  marketShock?: number;
}

const BANKING: Module = { label: "Module 01 · Canadian Banking 101", href: "/learn/banking-101" };
const CREDIT: Module = { label: "Module 02 · Credit & Building History", href: "/learn/credit" };
const TAX: Module = { label: "Module 03 · Tax-Advantaged Accounts", href: "/learn/tax-accounts" };
const INVEST: Module = { label: "Module 04 · Investing Fundamentals", href: "/learn/investing" };

export const STARTING_CASH = 3000;
/** Money left each month after rent, groceries and transit. */
export const MONTHLY_SURPLUS = 500;
/** ~20% yearly interest on unpaid debt. */
export const MONTHLY_DEBT_RATE = 0.017;
/** ~3% yearly interest on a high-interest savings account. */
export const MONTHLY_SAVINGS_RATE = 0.0025;

const month4WithCard: Scenario = {
  emoji: "🧾",
  title: "Your first credit card bill",
  description: "Your statement shows a $400 balance. The minimum payment is only $10.",
  module: CREDIT,
  choices: [
    {
      label: "Pay the full $400",
      effect: { cash: -400, credit: 30 },
      tone: "good",
      lesson:
        "Paying the full balance on time means zero interest, and payment history is the biggest factor in your credit score.",
    },
    {
      label: "Pay only the $10 minimum",
      effect: { cash: -10, debt: 390, credit: 5 },
      tone: "ok",
      lesson:
        "You avoided a late payment, but the remaining $390 now grows at about 20% a year. Minimum payments keep you in debt for years.",
    },
    {
      label: "Skip it, you'll pay next month",
      effect: { debt: 400, credit: -80 },
      tone: "bad",
      lesson:
        "A missed payment can stay on your credit report for about 6 years in Canada. Set up autopay for at least the minimum.",
    },
  ],
};

const month4NoCard: Scenario = {
  emoji: "🏠",
  title: "Your landlord offers rent reporting",
  description:
    "Your landlord uses a service that reports on-time rent payments to a credit bureau. It's free to join.",
  module: CREDIT,
  choices: [
    {
      label: "Sign up",
      effect: { setCredit: 600 },
      tone: "good",
      lesson:
        "Without a credit card, rent reporting is one way to start a credit history. A secured card is still the most common way.",
    },
    {
      label: "No thanks",
      effect: {},
      tone: "ok",
      lesson:
        "Without a credit history, landlords, phone companies and lenders can't assess you. Many newcomers wait too long to start.",
    },
  ],
};

/** The 12 months. Month 4 (index 3) depends on whether the player has a card. */
export function getScenario(index: number, hasCard: boolean): Scenario {
  if (index === 3) return hasCard ? month4WithCard : month4NoCard;
  return SCENARIOS[index];
}

export const TOTAL_MONTHS = 12;

const SCENARIOS: Scenario[] = [
  {
    emoji: "🏦",
    title: "Welcome to Canada! Time to open a bank account",
    description: "You landed with $3,000 in savings. Where will you keep your money?",
    module: BANKING,
    choices: [
      {
        label: "Newcomer package (no fees for the first year)",
        effect: {},
        tone: "good",
        lesson:
          "Most big Canadian banks offer newcomer packages with waived fees. Always ask. It saves you money while you settle in.",
      },
      {
        label: "Standard account ($16/month)",
        effect: { cash: -192 },
        tone: "ok",
        lesson: "That's $192 a year in fees. Compare packages before you sign.",
      },
      {
        label: "Keep it as cash at home",
        effect: { cash: -300 },
        tone: "bad",
        lesson:
          "Cash at home earns nothing, isn't insured, and builds no banking history. You also lost $300 during your move. CDIC insures eligible deposits up to $100,000.",
      },
    ],
  },
  {
    emoji: "💳",
    title: "Start building credit",
    description: "You have no Canadian credit history. A store clerk and your bank both offer you a card.",
    module: CREDIT,
    choices: [
      {
        label: "Secured credit card ($500 deposit)",
        effect: { cash: -500, savings: 500, hasCard: true, setCredit: 620 },
        tone: "good",
        lesson:
          "A secured card uses your deposit as the limit, so it's easy to get with no history. Your $500 is held as security and you get it back later.",
      },
      {
        label: "Store card at 29.99% (\"save 15% today!\")",
        effect: { debt: 300, hasCard: true, setCredit: 600 },
        tone: "ok",
        lesson:
          "It builds credit, but store cards often charge around 30% interest, and the signup discount pushed you to spend $300.",
      },
      {
        label: "No card, I'll avoid credit",
        effect: {},
        tone: "bad",
        lesson:
          "Avoiding credit sounds safe, but in Canada you need a credit history to rent, get a phone plan, or finance a car.",
      },
    ],
  },
  {
    emoji: "📱",
    title: "You need a phone plan",
    description: "You can bring your own phone on a cheap plan, or finance a brand-new phone.",
    module: BANKING,
    choices: [
      {
        label: "$40/month plan, keep my phone",
        effect: {},
        tone: "good",
        lesson: "Keeping fixed costs low early gives you room to save. Prepaid and BYOD plans are common in Canada.",
      },
      {
        label: "$95/month plan with a new phone",
        effect: { monthlyCost: 55 },
        tone: "bad",
        lesson:
          "That's $55 more every month, about $660 a year, locked in for 2 years. Recurring costs add up quietly.",
      },
    ],
  },
  month4WithCard, // placeholder, replaced by getScenario()
  {
    emoji: "🛟",
    title: "You have some extra money this month",
    description: "Things are going well and you have about $1,000 more than you need.",
    module: BANKING,
    choices: [
      {
        label: "Start an emergency fund in a high-interest savings account",
        effect: { cash: -1000, savings: 1000 },
        tone: "good",
        lesson:
          "An emergency fund (aim for 3–6 months of expenses) keeps a surprise bill from turning into debt.",
      },
      {
        label: "Leave it in chequing",
        effect: {},
        tone: "ok",
        lesson: "Chequing accounts usually pay almost no interest, and money that's easy to reach is easy to spend.",
      },
      {
        label: "Buy a 65\" TV",
        effect: { cash: -1200 },
        tone: "bad",
        lesson: "Enjoying your money is fine, but building a safety net first protects you from expensive debt later.",
      },
    ],
  },
  {
    emoji: "📈",
    title: "Your friend talks about investing in a TFSA",
    description: "You decide to put $1,000 into a Tax-Free Savings Account. What will you buy?",
    module: TAX,
    choices: [
      {
        label: "A broad, low-cost index ETF",
        effect: { cash: -1000, investments: 1000, investStyle: "etf" },
        tone: "good",
        lesson:
          "An index ETF spreads your money across hundreds of companies, so one company failing won't sink you. Note: newcomers' TFSA room only starts the year they become residents, not from 2009.",
      },
      {
        label: "A \"hot stock\" your friend recommends",
        effect: { cash: -1000, investments: 1000, investStyle: "stock" },
        tone: "ok",
        lesson:
          "A single stock can soar or crash. Without diversification, your result depends on luck. Watch how it moves in the coming months.",
      },
      {
        label: "Not now",
        effect: {},
        tone: "ok",
        lesson:
          "Waiting is OK while you build an emergency fund, but TFSA growth is tax-free, so time in the market helps.",
      },
    ],
  },
  {
    emoji: "🦷",
    title: "Surprise! A $800 dental bill",
    description: "A toothache turns into an $800 bill that isn't covered by your plan.",
    module: BANKING,
    choices: [
      {
        label: "Pay from savings",
        effect: { payFromSavings: 800 },
        tone: "good",
        lesson:
          "This is exactly what an emergency fund is for. If your savings were short, the rest came from your chequing account.",
      },
      {
        label: "Put it on a credit card",
        effect: { debt: 800, credit: -10 },
        tone: "ok",
        lesson: "It works short-term, but at about 20% interest an unpaid balance gets expensive fast.",
      },
      {
        label: "Take a payday loan",
        effect: { debt: 920, credit: -20 },
        tone: "bad",
        lesson:
          "Payday loans can cost around $14–15 per $100 borrowed for just two weeks, equal to hundreds of percent a year. Avoid them.",
      },
    ],
  },
  {
    emoji: "📉",
    title: "The stock market just fell 15%!",
    description:
      "Headlines are scary. If you invested in Month 6, your balance just dropped. What do you do?",
    module: INVEST,
    marketShock: -0.15,
    choices: [
      {
        label: "Sell everything before it gets worse",
        effect: { sellAll: true, investStyle: "none" },
        tone: "bad",
        lesson:
          "Selling after a drop locks in the loss and misses the recovery. Markets have historically recovered from every major drop, though it can take time.",
      },
      {
        label: "Hold and stay calm",
        effect: {},
        tone: "good",
        lesson: "Long-term investors expect drops. Staying invested lets you benefit when prices recover.",
      },
      {
        label: "Invest $500 more while prices are low",
        effect: { cash: -500, investments: 500 },
        tone: "good",
        lesson:
          "Buying regularly, even when prices fall, can lower your average cost. Only invest money you won't need soon.",
      },
    ],
  },
  {
    emoji: "🏔️",
    title: "Friends invite you on a $1,500 trip to Banff",
    description: "It sounds amazing. How will you pay for it?",
    module: CREDIT,
    choices: [
      {
        label: "Suggest a cheaper weekend trip ($300)",
        effect: { cash: -300 },
        tone: "good",
        lesson: "Fun on a budget! Spending within your plan keeps your goals on track.",
      },
      {
        label: "Pay the $1,500 with cash",
        effect: { cash: -1500 },
        tone: "ok",
        lesson: "No debt, but a big chunk of your cushion is gone. Saving for trips in advance makes this easier.",
      },
      {
        label: "Put it all on credit",
        effect: { debt: 1500, credit: -40 },
        tone: "bad",
        lesson:
          "Using most of your credit limit (high utilization) lowers your score. Try to keep balances under 30% of your limit.",
      },
    ],
  },
  {
    emoji: "🧮",
    title: "It's tax season",
    description: "Your first Canadian tax return is due April 30. Is it worth the effort?",
    module: TAX,
    choices: [
      {
        label: "File on time (free tax clinic or certified free software)",
        effect: { cash: 600 },
        tone: "good",
        lesson:
          "Filing unlocks benefits like the GST/HST credit and creates RRSP room, even with low income. Many newcomers get money back. (Example amount.)",
      },
      {
        label: "Skip it, I barely earned anything",
        effect: {},
        tone: "bad",
        lesson:
          "If you don't file, you can miss out on benefits and credits you qualify for. Free tax clinics in Canada help newcomers file.",
      },
    ],
  },
  {
    emoji: "🏡",
    title: "Dreaming of buying a home someday",
    description: "You learn about the First Home Savings Account (FHSA).",
    module: TAX,
    choices: [
      {
        label: "Open an FHSA and contribute $1,000",
        effect: { cash: -1000, savings: 1000 },
        tone: "good",
        lesson:
          "The FHSA lets first-time buyers save up to $8,000 a year ($40,000 lifetime). Contributions are tax-deductible, and qualifying home withdrawals are tax-free.",
      },
      {
        label: "Skip it for now",
        effect: {},
        tone: "ok",
        lesson:
          "FHSA room only starts once you open the account, so opening one early, even with a small amount, starts the clock.",
      },
    ],
  },
  {
    emoji: "☎️",
    title: "\"This is the CRA. You owe taxes. Pay now in gift cards or be arrested.\"",
    description: "The caller sounds official and very urgent.",
    module: BANKING,
    choices: [
      {
        label: "Hang up and call the CRA's official number",
        effect: {},
        tone: "good",
        lesson:
          "The CRA never demands payment by gift card or crypto and never threatens arrest. Always verify using the number on canada.ca.",
      },
      {
        label: "Buy $500 in gift cards to be safe",
        effect: { cash: -500 },
        tone: "bad",
        lesson: "This is a common scam targeting newcomers. Report it to the Canadian Anti-Fraud Centre.",
      },
      {
        label: "Give them your SIN to \"verify\"",
        effect: { credit: -50 },
        tone: "bad",
        lesson:
          "Your SIN can be used for identity theft and fraudulent credit in your name. Only share it when legally required.",
      },
    ],
  },
];
