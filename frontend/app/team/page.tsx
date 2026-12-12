"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { TEAM_MEMBERS, TeamMember } from "@/lib/team";
import SiteFooter from "../site-footer";

function TeamAvatar({ member }: { member: TeamMember }) {
  const [imgFailed, setImgFailed] = useState(false);

  if (imgFailed) {
    return (
      <div
        className={`team-avatar-fallback team-avatar-${member.accent}`}
        aria-label={`${member.name} initials`}
      >
        {member.initials}
      </div>
    );
  }

  return (
    <img
      src={member.photo}
      alt={member.name}
      width={72}
      height={72}
      className="team-avatar-img"
      onError={() => setImgFailed(true)}
    />
  );
}

function LinkedInIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77z" />
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 2A10 10 0 0 0 2 12c0 4.42 2.87 8.17 6.84 9.5.5.08.66-.23.66-.5v-1.69c-2.77.6-3.36-1.34-3.36-1.34-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.87 1.52 2.34 1.07 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.92 0-1.11.38-2 1.03-2.71-.1-.25-.45-1.29.1-2.64 0 0 .84-.27 2.75 1.02.79-.22 1.65-.33 2.5-.33.85 0 1.71.11 2.5.33 1.91-1.29 2.75-1.02 2.75-1.02.55 1.35.2 2.39.1 2.64.65.71 1.03 1.6 1.03 2.71 0 3.82-2.34 4.66-4.57 4.91.36.31.69.92.69 1.85V21c0 .27.16.59.67.5C19.14 20.16 22 16.42 22 12A10 10 0 0 0 12 2z" />
    </svg>
  );
}

export default function TeamPage() {
  const [drawerOpen, setDrawerOpen] = useState(false);

  useEffect(() => {
    if (!drawerOpen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [drawerOpen]);

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <Link href="/" className="brand brand-link">
          <span>
            SURGE<span className="brand-light">EGRESS</span>
          </span>
          <span className="brand-tag">DEMAND INTELLIGENCE</span>
        </Link>
        <div className="topbar-right">
          <span className="topbar-date">NYC · 2025 HOLDOUT</span>
          <Link href="/team" className="topbar-team-pill topbar-team-pill-active" aria-current="page">
            Team
          </Link>
          <button
            type="button"
            className="drawer-toggle"
            aria-label="Open navigation menu"
            aria-expanded={drawerOpen}
            onClick={() => setDrawerOpen(true)}
          >
            <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
              <path d="M4 7h16M4 12h16M4 17h16" />
            </svg>
          </button>
        </div>
      </header>

      {drawerOpen && (
        <div className="drawer-backdrop" onClick={() => setDrawerOpen(false)} role="presentation">
          <aside
            className="nav-drawer"
            role="dialog"
            aria-modal="true"
            aria-label="Navigation drawer"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="drawer-head">
              <div>
                <span className="eyebrow">
                  <span className="eyebrow-dot" />
                  NAVIGATION
                </span>
                <strong>SurgeEgress Views</strong>
              </div>
              <button
                type="button"
                className="drawer-close"
                aria-label="Close navigation menu"
                onClick={() => setDrawerOpen(false)}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M6 6l12 12M18 6 6 18" />
                </svg>
              </button>
            </div>

            <div className="drawer-section">
              <span className="drawer-label">PRODUCT VIEWS</span>
              <Link href="/?view=rider" className="drawer-item" onClick={() => setDrawerOpen(false)}>
                <span className="tab-index">01</span>
                <div>
                  <strong>Rider View</strong>
                  <small>Passenger fare spikes &amp; cheapest pickup zones</small>
                </div>
              </Link>
              <Link href="/?view=driver" className="drawer-item" onClick={() => setDrawerOpen(false)}>
                <span className="tab-index">02</span>
                <div>
                  <strong>Driver View</strong>
                  <small>Pickup demand surges &amp; driver payouts</small>
                </div>
              </Link>
              <Link href="/?view=simulate" className="drawer-item" onClick={() => setDrawerOpen(false)}>
                <span className="tab-index">03</span>
                <div>
                  <strong>Scenario Lab</strong>
                  <small>What-if demand, fare &amp; pay simulator</small>
                </div>
              </Link>
            </div>

            <div className="drawer-section">
              <span className="drawer-label">TECHNICAL BENCHMARKS</span>
              <Link href="/?view=events" className="drawer-item" onClick={() => setDrawerOpen(false)}>
                <span className="tab-index">04</span>
                <div>
                  <strong>Event Explorer (99 Holdout Events)</strong>
                  <small>Jul–Dec 2025 test split &amp; zone choropleths</small>
                </div>
              </Link>
              <Link href="/?view=metrics" className="drawer-item" onClick={() => setDrawerOpen(false)}>
                <span className="tab-index">05</span>
                <div>
                  <strong>Model Performance &amp; SHAP</strong>
                  <small>LightGBM vs. baselines &amp; feature attribution</small>
                </div>
              </Link>
            </div>

            <div className="drawer-section">
              <span className="drawer-label">PROJECT &amp; CREDITS</span>
              <Link
                href="/team"
                className="drawer-item drawer-item-active"
                aria-current="page"
                onClick={() => setDrawerOpen(false)}
              >
                <span className="tab-index">06</span>
                <div>
                  <strong>Meet the Team</strong>
                  <small>The four builders behind SurgeEgress</small>
                </div>
              </Link>
            </div>
          </aside>
        </div>
      )}

      <div className="page-wrap">
        <div className="team-back-row">
          <Link href="/" className="secondary-button team-back-btn">
            ← Back to Forecast Dashboard
          </Link>
        </div>

        <section className="hero-row hero-compact">
          <div>
            <div className="eyebrow">
              <span className="eyebrow-dot" />
              PROJECT &amp; CREDITS
            </div>
            <h1>
              Meet the <em>team.</em>
            </h1>
            <p>
              SurgeEgress predicts post-event rideshare demand, passenger fares, and driver payouts around Barclays Center and Citi Field using NYC TLC trip data, event schedules, and LightGBM.
            </p>
          </div>
          <div className="hero-note">
            <span>04 BUILDERS</span>
            <p>
              Data engineering, ML modeling,
              <br />
              FastAPI serving &amp; Next.js UI.
            </p>
          </div>
        </section>

        <section className="team-grid" aria-label="SurgeEgress team members">
          {TEAM_MEMBERS.map((member) => (
            <article key={member.id} className="team-card">
              <div className="team-card-head">
                <TeamAvatar member={member} />
                <div className="team-card-meta">
                  <span className="team-role-pill">{member.role}</span>
                  <h2>{member.name}</h2>
                </div>
              </div>
              <p className="team-card-bio">{member.contribution}</p>
              <div className="team-card-links">
                <a
                  href={member.linkedin}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="team-social-btn team-social-linkedin"
                >
                  <LinkedInIcon />
                  LinkedIn
                </a>
                <a
                  href={member.github}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="team-social-btn team-social-github"
                >
                  <GitHubIcon />
                  GitHub
                </a>
              </div>
            </article>
          ))}
        </section>

        <SiteFooter />
      </div>
    </main>
  );
}
