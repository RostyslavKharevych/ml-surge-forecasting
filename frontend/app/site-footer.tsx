"use client";

import Link from "next/link";
import { FOOTER_TEAM_MEMBERS } from "@/lib/team";

export default function SiteFooter() {
  return (
    <footer className="page-footer">
      <div className="page-footer-top">
        <span>
          SurgeEgress <b>·</b> EGRESS DEMAND INTELLIGENCE
        </span>
        <span className="page-footer-venues">
          BARCLAYS CENTER <i /> CITI FIELD <i /> NEW YORK CITY
        </span>
      </div>
      <div className="built-by-strip" aria-label="Project builders">
        <span className="built-by-label">Built by</span>
        <div className="built-by-list">
          {FOOTER_TEAM_MEMBERS.map((member, index) => (
            <span key={member.id} className="built-by-person">
              <a
                href={member.linkedin}
                target="_blank"
                rel="noopener noreferrer"
                className="built-by-link"
                aria-label={`${member.name} on LinkedIn`}
              >
                {member.name}
              </a>
              <a
                href={member.github}
                target="_blank"
                rel="noopener noreferrer"
                className="built-by-gh"
                aria-label={`${member.name} on GitHub`}
                title={`${member.name} GitHub`}
              >
                GH
              </a>
              {index < FOOTER_TEAM_MEMBERS.length - 1 && (
                <span className="built-by-sep" aria-hidden="true">
                  ,
                </span>
              )}
            </span>
          ))}
        </div>
        <Link href="/team" className="built-by-team-link">
          Meet the Team →
        </Link>
      </div>
    </footer>
  );
}
