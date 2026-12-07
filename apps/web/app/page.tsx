'use client';

import { useState, useEffect, useRef } from 'react';
import { useRouter } from 'next/navigation';
import styles from './page.module.css';
import SiteHeader from './components/SiteHeader';

interface Badge {
  section: string;
  label: string;
  title: string;
  replaces: string;
  in_force: boolean;
}

const BNS_START = '2024-07-01';

const MIN_CHARS = 50;
const MAX_CHARS = 3000;

const EXAMPLES: { label: string; text: string; location: string; date: string }[] = [
  {
    label: 'Hit and run',
    location: 'Pune, Maharashtra',
    date: '2025-03-12',
    text:
      'On the night of 12 March, a speeding car hit a pedestrian who was crossing FC Road near the Deccan bus stop. ' +
      'The driver did not stop; it was a hit and run, and the car was later traced through CCTV footage from a nearby shop. ' +
      'The pedestrian, a 58-year-old man, suffered a serious injury: a fractured leg and a head wound.',
  },
  {
    label: 'Online fraud',
    location: 'Bengaluru, Karnataka',
    date: '2025-11-04',
    text:
      'A caller posing as a bank officer said my account would be blocked and asked me to share an OTP. ' +
      'Minutes later Rs. 48,000 was debited in three UPI transfers. The same day my email account was hacked and the ' +
      'password changed. I have the call log, the SMS alerts and the bank statement. This looks like a planned fraud.',
  },
  {
    label: 'Old IPC case',
    location: 'Hyderabad, Telangana',
    date: '2023-08-20',
    text:
      'In August 2023 my business partner collected Rs. 6 lakh from me to buy stock for our shop. He never bought the ' +
      'stock and kept the money. When I asked, he threatened to kill me. The police registered an FIR under IPC 406 and ' +
      'IPC 420, and the threat under IPC 506. I have bank transfer records and WhatsApp messages.',
  },
];

const STEPS: { verb: string; text: string }[] = [
  { verb: 'Detect', text: 'Finds the offences in your words and turns any old IPC numbers into BNS.' },
  { verb: 'Date', text: 'Picks the code that applies: IPC before 1 July 2024, BNS from then on.' },
  { verb: 'Retrieve', text: 'Pulls the matching BNS, IT Act, Motor Vehicles and DV Act sections.' },
  { verb: 'Argue', text: 'Drafts prosecution and defense from those sections only.' },
  { verb: 'Ask', text: 'Lists the facts that would change the analysis.' },
];

export default function Home() {
  const router = useRouter();
  const [caseText, setCaseText] = useState('');
  const [location, setLocation] = useState('');
  const [incidentDate, setIncidentDate] = useState('');
  const [conversions, setConversions] = useState<string[]>([]);
  const [apiKey, setApiKey] = useState('');
  const [badges, setBadges] = useState<Badge[]>([]);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Ref for debouncing jurisdiction detection
  const timeoutRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    // Debounce jurisdiction detect to avoid spamming the API
    if (caseText.length < 15) {
      setBadges([]);
      setConversions([]);
      return;
    }

    if (timeoutRef.current) clearTimeout(timeoutRef.current);

    timeoutRef.current = setTimeout(async () => {
      try {
        const res = await fetch('/api/proxy/detect-jurisdiction', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: caseText }),
        });
        if (res.ok) {
          const data = await res.json();
          setBadges(data.badges || []);
          setConversions(data.conversions || []);
        }
      } catch (err) {
        console.error('Failed to detect jurisdiction live', err);
      }
    }, 500);

    return () => {
      if (timeoutRef.current) clearTimeout(timeoutRef.current);
    };
  }, [caseText]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!caseText || caseText.length < MIN_CHARS) return;

    setIsAnalyzing(true);
    setError(null);

    try {
      // Non-streaming request: get the case id back, then open the results page.
      const res = await fetch('/api/proxy/analyze-case', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          case_text: caseText,
          location: location || 'India',
          incident_date: incidentDate || undefined,
          groq_api_key: apiKey || undefined,
          stream: false,
        }),
      });

      const data = await res.json();

      if (res.ok && data.case_id) {
        router.push(`/results/${data.case_id}`);
      } else {
        const detail = data.detail;
        const message = Array.isArray(detail) ? detail[0]?.msg : detail?.message;
        setError(message || 'The analysis failed. Please try again.');
        setIsAnalyzing(false);
      }
    } catch (err) {
      console.error(err);
      setError('Could not reach the analysis service. Check that the API is running on port 8000.');
      setIsAnalyzing(false);
    }
  };

  const remaining = MIN_CHARS - caseText.length;
  const today = new Date().toISOString().slice(0, 10);
  const oldCode = incidentDate !== '' && incidentDate < BNS_START;

  return (
    <div className={styles.page}>
      <SiteHeader current="analyze" />

      <main className={styles.main}>
        <section className={styles.intro}>
          <h1 className={`${styles.title} reveal`}>Both sides of the case, under India&apos;s new criminal laws.</h1>
          <p className={`${styles.lede} reveal`} style={{ '--i': 1 } as React.CSSProperties}>
            Describe what happened. Get the Bharatiya Nyaya Sanhita sections that apply, what they were called under
            the old IPC, the arguments on both sides, and the facts still missing.
          </p>

          <dl className={`${styles.steps} reveal`} style={{ '--i': 2 } as React.CSSProperties}>
            {STEPS.map((s) => (
              <div key={s.verb} className={styles.step}>
                <dt>{s.verb}</dt>
                <dd>{s.text}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className={`${styles.panel} reveal`} style={{ '--i': 1 } as React.CSSProperties}>
          <form onSubmit={handleSubmit} noValidate>
            <div className={styles.fieldBlock}>
              <div className={styles.labelRow}>
                <label className="field-label" htmlFor="caseText">
                  What happened?
                </label>
                <div className={styles.examples}>
                  <span>Try:</span>
                  {EXAMPLES.map((ex) => (
                    <button
                      key={ex.label}
                      type="button"
                      className={styles.exampleBtn}
                      onClick={() => {
                        setCaseText(ex.text);
                        setLocation(ex.location);
                        setIncidentDate(ex.date);
                      }}
                    >
                      {ex.label}
                    </button>
                  ))}
                </div>
              </div>
              <textarea
                id="caseText"
                className={`field ${styles.narrative}`}
                value={caseText}
                maxLength={MAX_CHARS}
                onChange={(e) => setCaseText(e.target.value)}
                placeholder="Who was involved, what happened, when and where. Plain language is fine."
                required
              />
              <div className={styles.metaRow}>
                <span className="field-help">
                  {remaining > 0 ? `${remaining} more characters needed` : 'Ready to analyze'}
                </span>
                <span className={`mono ${styles.counter}`}>
                  {caseText.length} / {MAX_CHARS}
                </span>
              </div>
            </div>

            <div className={styles.detected} aria-live="polite">
              <span className={styles.detectedLabel}>Likely sections</span>
              {badges.length > 0 ? (
                <ul className={styles.badges}>
                  {badges.map((badge) => (
                    <li
                      key={badge.section}
                      className={`${styles.badge} ${badge.in_force ? '' : styles.badgeOff}`}
                      title={`${badge.title}${badge.in_force ? '' : ' (not yet in force)'}`}
                    >
                      <span className="mono">{badge.label}</span>
                      {badge.replaces && <span className={styles.badgeWas}>was {badge.replaces}</span>}
                    </li>
                  ))}
                </ul>
              ) : (
                <span className={styles.detectedEmpty}>Detected as you type</span>
              )}
              {conversions.length > 0 && (
                <p className={styles.conversions}>
                  Old IPC numbers in your text:{' '}
                  {conversions.map((c, i) => (
                    <span key={c} className="mono">
                      {i > 0 && ', '}
                      {c}
                    </span>
                  ))}
                </p>
              )}
            </div>

            <div className={`${styles.fieldBlock} ${styles.twoCol}`}>
              <div>
                <label className="field-label" htmlFor="location">
                  Where did it happen?
                </label>
                <input
                  id="location"
                  type="text"
                  className="field"
                  value={location}
                  onChange={(e) => setLocation(e.target.value)}
                  placeholder="City or state, e.g. Pune"
                />
              </div>
              <div>
                <label className="field-label" htmlFor="incidentDate">
                  When did it happen?
                </label>
                <input
                  id="incidentDate"
                  type="date"
                  className="field"
                  value={incidentDate}
                  max={today}
                  onChange={(e) => setIncidentDate(e.target.value)}
                />
              </div>
            </div>
            <p className={`field-help ${oldCode ? styles.codeNoteOld : ''}`}>
              {incidentDate === ''
                ? 'Optional. The date decides the code: IPC before 1 July 2024, BNS on or after.'
                : oldCode
                  ? 'Before 1 July 2024: the IPC applies. Sections are shown in BNS with their IPC equivalents.'
                  : 'On or after 1 July 2024: the Bharatiya Nyaya Sanhita applies.'}
            </p>

            <details className={styles.keyDetails}>
              <summary>Use your own Groq API key</summary>
              <div className={styles.keyBody}>
                <label className="field-label" htmlFor="apiKey">
                  Groq API key
                </label>
                <input
                  id="apiKey"
                  type="password"
                  className="field"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="gsk_..."
                  autoComplete="off"
                />
                <p className="field-help">
                  Optional. Overrides the server key for this request. Get one at{' '}
                  <a href="https://console.groq.com/keys" target="_blank" rel="noreferrer" className={styles.inlineLink}>
                    console.groq.com
                  </a>
                  .
                </p>
              </div>
            </details>

            <button type="submit" className={`btn-primary ${styles.submit}`} disabled={isAnalyzing || caseText.length < MIN_CHARS}>
              {isAnalyzing ? 'Analyzing case...' : 'Analyze case'}
            </button>
            {isAnalyzing && <div className={styles.progress} aria-hidden="true" />}
            {error && (
              <p className="inline-error" role="alert">
                {error}
              </p>
            )}
          </form>
        </section>
      </main>

      <footer className={styles.footer}>
        <span>AI-generated analysis for understanding a situation. It is not legal advice.</span>
        <span className="credit">
          Built on{' '}
          <a href="https://github.com/ayushcody/andhakaanun" target="_blank" rel="noreferrer">
            AndhaKaanun
          </a>{' '}
          by Ayush Chougula (MIT).
        </span>
      </footer>
    </div>
  );
}
