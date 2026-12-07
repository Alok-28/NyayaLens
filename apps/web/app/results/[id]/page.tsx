import { notFound } from 'next/navigation';
import styles from './page.module.css';
import FollowUpEngine from './FollowUpEngine';
import SiteHeader from '../../components/SiteHeader';

interface Law {
  section: string;
  title: string;
  similarity_score: number;
  explanation: string;
  applies_because: string;
  replaces?: string | null;
  max_punishment?: string | null;
  bailable?: boolean | null;
  cognizable?: boolean | null;
  in_force?: boolean;
  change_note?: string | null;
  cited_as?: string | null;
}

function formatDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00`);
  return d.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });
}

/** "IPC 336, 337, 338" → "IPC 336, 337, 338"; non-IPC predecessors are hidden. */
function ipcPredecessor(replaces?: string | null): string | null {
  return replaces && replaces.startsWith('IPC') ? replaces : null;
}

function LawCard({ law, oldCode }: { law: Law; oldCode: boolean }) {
  const was = ipcPredecessor(law.replaces);
  const inForce = law.in_force !== false;
  return (
    <article className={`${styles.law} ${inForce ? '' : styles.lawOff}`}>
      <div className={styles.lawHead}>
        <span className={styles.lawCodes}>
          <span className={`mono ${styles.lawCode}`}>{law.section}</span>
          {was && (
            <span className={`tag ${oldCode ? 'tag-accent' : ''}`} title="Equivalent section in the repealed IPC">
              {oldCode ? `applies as ${was}` : `was ${was}`}
            </span>
          )}
        </span>
        <span className={`mono ${styles.lawScore}`} title="Retrieval relevance score">
          match {law.similarity_score.toFixed(2)}
        </span>
      </div>
      <h3 className={styles.lawTitle}>{law.title}</h3>
      {!inForce && (
        <p className={styles.lawWarn}>
          Not in force yet. This sub-section has not been notified, so it cannot be charged today.
        </p>
      )}
      <p className={styles.lawText}>{law.explanation}</p>
      <p className={styles.lawWhy}>
        <strong>Why it applies.</strong> {law.applies_because}
      </p>
      {(law.max_punishment || law.bailable != null) && (
        <dl className={styles.lawFacts}>
          {law.max_punishment && (
            <div>
              <dt>{oldCode ? 'Punishment under BNS' : 'Punishment'}</dt>
              <dd>{law.max_punishment}</dd>
            </div>
          )}
          {law.bailable != null && (
            <div>
              <dt>Bail</dt>
              <dd>{law.bailable ? 'Bailable' : 'Non-bailable'}</dd>
            </div>
          )}
          {law.cognizable != null && (
            <div>
              <dt>Arrest</dt>
              <dd>{law.cognizable ? 'Cognizable (no warrant needed)' : 'Non-cognizable (warrant needed)'}</dd>
            </div>
          )}
        </dl>
      )}
      {law.change_note && <p className={styles.lawChange}>{law.change_note}</p>}
      {law.cited_as && (
        <p className={styles.lawCorrected}>
          The model cited <span className="mono">{law.cited_as}</span>; corrected to{' '}
          <span className="mono">{law.section}</span>.
        </p>
      )}
    </article>
  );
}

function prettyDomain(domain: string): string {
  const [head, ...rest] = domain.split('_');
  const base = head.charAt(0).toUpperCase() + head.slice(1);
  return rest.length ? `${base} (${rest.join(' ')})` : base;
}

function confidenceBand(score: number): { label: string; tone: 'high' | 'medium' | 'low' } {
  if (score >= 0.7) return { label: 'High confidence', tone: 'high' };
  if (score >= 0.45) return { label: 'Medium confidence', tone: 'medium' };
  return { label: 'Low confidence', tone: 'low' };
}

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className={styles.page}>
      <SiteHeader current="results" />
      {children}
    </div>
  );
}

// Next.js 14 Server Component Page
export default async function ResultsPage({ params }: { params: { id: string } }) {
  const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';

  let data;
  let status = 0;
  try {
    const res = await fetch(`${API_URL}/cases/${params.id}`, {
      // Always fetch fresh: a refinement overwrites the stored analysis.
      next: { revalidate: 0 },
    });
    status = res.status;
    if (res.ok) data = await res.json();
    else if (status !== 404) throw new Error(`Failed to fetch case: ${res.statusText}`);
  } catch (error) {
    console.error(error);
    return (
      <Shell>
        <div className={styles.stateBox}>
          <h1>Could not load this analysis</h1>
          <p>The API did not respond. Make sure the backend is running, then reload this page.</p>
        </div>
      </Shell>
    );
  }

  if (status === 404) notFound();

  const caseData = data.analysis;

  if (!caseData) {
    return (
      <Shell>
        <div className={styles.stateBox}>
          <h1>No analysis for this case yet</h1>
          <p>The analysis is still pending or did not complete. Submit the case again from the start page.</p>
        </div>
      </Shell>
    );
  }

  const score: number = caseData.confidence_score ?? 0;
  const band = confidenceBand(score);
  const domains: string[] = data.jurisdiction?.domain ?? [];
  const laws: Law[] = caseData.laws ?? [];
  const timeline: string[] = caseData.timeline ?? [];
  const code: string = data.jurisdiction?.code ?? 'BNS';
  const oldCode = code === 'IPC';
  const incidentDate: string | null = data.jurisdiction?.incident_date ?? null;
  const conversions: string[] = data.jurisdiction?.ipc_conversions ?? [];

  return (
    <Shell>
      <main className={styles.main}>
        <header className={`${styles.header} reveal`}>
          <h1 className={styles.title}>Case analysis</h1>
          <ul className={styles.meta}>
            {data.location && <li>{data.location}</li>}
            {domains.map((d) => (
              <li key={d}>{prettyDomain(d)}</li>
            ))}
            {incidentDate && <li>{formatDate(incidentDate)}</li>}
            <li className={oldCode ? styles.codeOld : styles.codeNew}>
              {oldCode ? 'IPC applies' : 'BNS applies'}
            </li>
            <li>
              {laws.length} {laws.length === 1 ? 'section' : 'sections'} cited
            </li>
            <li className={`${styles.confidence} ${styles[band.tone]}`}>
              <span className="mono">{Math.round(score * 100)}%</span> {band.label}
            </li>
          </ul>
          {oldCode && (
            <p className={styles.codeBanner}>
              The incident happened before the Bharatiya Nyaya Sanhita came into force on 1 July 2024, so it is
              governed by the Indian Penal Code (BNS section 358). Sections are listed under their BNS numbers with the
              IPC section that applies; where the BNS changed the punishment, the IPC punishment is the one that
              counts.
            </p>
          )}
          {conversions.length > 0 && (
            <p className={styles.conversionNote}>
              Old IPC numbers in the narrative:{' '}
              {conversions.map((c, i) => (
                <span key={c} className="mono">
                  {i > 0 && ', '}
                  {c}
                </span>
              ))}
            </p>
          )}
          {data.input_text && (
            <details className={styles.narrative}>
              <summary>Case narrative as submitted</summary>
              <p>{data.input_text}</p>
            </details>
          )}
        </header>

        <section className={`${styles.summary} reveal`} style={{ '--i': 1 } as React.CSSProperties}>
          <h2 className={styles.h2}>Summary</h2>
          <p className={styles.summaryText}>{caseData.summary}</p>
          {timeline.length > 0 && (
            <ol className={styles.timeline}>
              {timeline.map((t, i) => (
                <li key={i}>{t}</li>
              ))}
            </ol>
          )}
        </section>

        <section className={`${styles.argument} reveal`} style={{ '--i': 2 } as React.CSSProperties}>
          <div className={styles.side}>
            <h2 className={styles.sideTitle}>Prosecution</h2>
            <p className={styles.mainArg}>{caseData.prosecution?.main_argument}</p>
            {caseData.prosecution?.strongest_points?.length > 0 && (
              <>
                <h3 className={styles.h3}>Strongest points</h3>
                <ul className={styles.points}>
                  {caseData.prosecution.strongest_points.map((pt: string, i: number) => (
                    <li key={i}>{pt}</li>
                  ))}
                </ul>
              </>
            )}
            <div className={styles.sideNote}>
              <h3 className={styles.h3}>Burden of proof</h3>
              <p>{caseData.prosecution?.burden_of_proof}</p>
            </div>
          </div>

          <div className={styles.versus} aria-hidden="true">
            <span>v.</span>
          </div>

          <div className={styles.side}>
            <h2 className={styles.sideTitle}>Defense</h2>
            <p className={styles.mainArg}>{caseData.defense?.main_argument}</p>
            {caseData.defense?.counter_points?.length > 0 && (
              <>
                <h3 className={styles.h3}>Counter points</h3>
                <ul className={styles.points}>
                  {caseData.defense.counter_points.map((pt: string, i: number) => (
                    <li key={i}>{pt}</li>
                  ))}
                </ul>
              </>
            )}
            {caseData.defense?.possible_loopholes?.length > 0 && (
              <div className={styles.sideNote}>
                <h3 className={styles.h3}>Possible loopholes</h3>
                <ul className={styles.points}>
                  {caseData.defense.possible_loopholes.map((pt: string, i: number) => (
                    <li key={i}>{pt}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </section>

        <section className={`${styles.block} reveal`} style={{ '--i': 3 } as React.CSSProperties}>
          <h2 className={styles.h2}>Sections cited</h2>
          <p className={styles.blockLede}>
            Only sections retrieved for this case can be cited. Anything else the model names is removed, and
            punishment and bail details come from the bundled dataset, not from the model.
          </p>
          {laws.length > 0 ? (
            <div className={styles.laws}>
              {laws.map((law, i) => (
                <LawCard key={`${law.section}-${i}`} law={law} oldCode={oldCode} />
              ))}
            </div>
          ) : (
            <p className={styles.empty}>No sections from the index matched this case.</p>
          )}
        </section>

        <section className={`${styles.block} reveal`} style={{ '--i': 4 } as React.CSSProperties}>
          <h2 className={styles.h2}>Possible consequences</h2>
          <dl className={styles.consequences}>
            <div>
              <dt>Criminal</dt>
              <dd>{caseData.consequences?.criminal}</dd>
            </div>
            <div>
              <dt>Civil</dt>
              <dd>{caseData.consequences?.civil}</dd>
            </div>
            <div>
              <dt>Bail</dt>
              <dd>{caseData.consequences?.bail_status}</dd>
            </div>
          </dl>
        </section>

        <FollowUpEngine caseId={params.id} missingInfo={caseData.missing_info} />

        <footer className={styles.disclaimer}>{caseData.disclaimer}</footer>
      </main>
    </Shell>
  );
}
