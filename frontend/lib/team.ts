export type TeamMember = {
  id: string;
  name: string;
  initials: string;
  role: string;
  contribution: string;
  photo: string;
  linkedin: string;
  github: string;
  accent: "lime" | "blue";
};

export const TEAM_MEMBERS: TeamMember[] = [
  {
    id: "rostyslav",
    name: "Rostyslav Kharevych",
    initials: "RK",
    role: "Full-Stack Systems & Pricing ML",
    contribution:
      "Led pipeline integration, regime-split fare & driver-pay modeling, metrics API, and the Rider/Driver/Scenario Lab UI.",
    photo: "/team/rostyslav.jpeg",
    linkedin: "https://www.linkedin.com/in/rkharevych/",
    github: "https://github.com/RostyslavKharevych",
    accent: "lime",
  },
  {
    id: "thiri",
    name: "Thiri Myat Noe",
    initials: "TM",
    role: "Machine Learning & Feature Engineering",
    contribution:
      "Built advance-only egress feature engineering, LightGBM/XGBoost/Ridge surge forecasting models, and holdout evaluation.",
    photo: "/team/thiri.jpeg",
    linkedin: "https://www.linkedin.com/in/thirimn/",
    github: "https://github.com/thirimyatnoe-dev",
    accent: "blue",
  },
  {
    id: "jacky",
    name: "Jacky Ye",
    initials: "JY",
    role: "Frontend Dashboard & Venue Data",
    contribution:
      "Built the Next.js Vercel dashboard, Citi Field event & pickup ingestion, model metrics panel, historical zone map, and showcase examples.",
    photo: "/team/jacky.jpeg",
    linkedin: "https://www.linkedin.com/in/jacky-ye-3177222a2/",
    github: "https://github.com/JackyYe23",
    accent: "lime",
  },
  {
    id: "rajit",
    name: "Rajit Ahmed",
    initials: "RA",
    role: "Backend API & Data Pipeline Architecture",
    contribution:
      "Engineered the FastAPI Contract 3 endpoints, /simulate scenario engine, clean-week baseline pipeline, weather/box-score ingestion, and serving artifacts.",
    photo: "/team/rajit.png",
    linkedin: "https://www.linkedin.com/in/rajitahmed/",
    github: "https://github.com/rajitahmed",
    accent: "blue",
  },
];

export const FOOTER_TEAM_MEMBERS: TeamMember[] = [...TEAM_MEMBERS].sort((a, b) =>
  a.name.localeCompare(b.name),
);
