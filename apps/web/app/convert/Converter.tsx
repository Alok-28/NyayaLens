'use client';

import { useEffect, useMemo, useState } from 'react';
import styles from './page.module.css';

interface Row {
  ipc: string | null;
  bns: string | null;
  title: string;
  note: string;
  section_id: string | null;
}

interface LawRecord {
  section_id: string;
  label: string;
  simplified: string;
  max_punishment: string;
  bailable: boolean;
  cognizable: boolean;
  in_force: boolean;
  change_note: string;
}

type Code = 'any' | 'ipc' | 'bns';

const QUICK = ['302', '304A', '420', '498A', '376', '506', '354', '379'];

/** "IPC 420", "s. 420", "420 ipc" → { code, number } */
function parseQuery(raw: string): { code: Code; number: string; words: string } {
  const text = raw.trim().toLowerCase();
  const code: Code = /\bbns\b|nyaya/.test(text) ? 'bns' : /\bipc\b|penal/.test(text) ? 'ipc' : 'any';
  const num = text.match(/\d{1,3}[a-z]{0,2}(\(\d+\))?(\([a-z]\))?/);
  const words = text.replace(/\b(ipc|bns|section|sec|s\.)\b/g, '').replace(/\d+\S*/g, '').trim();
  return { code, number: num ? num[0].toUpperCase().replace(/\(([A-Z])\)$/, (m) => m.toLowerCase()) : '', words };
}

function bnsParts(bns: string | null): string[] {
  return (bns ?? '').split(',').map((p) => p.trim()).filter(Boolean);
}

function matches(row: Row, q: ReturnType<typeof parseQuery>): number {
  // Higher is better; 0 means no match.
  if (q.number) {
    const ipcHit = (row.ipc ?? '').toUpperCase() === q.number;
    const bnsExact = bnsParts(row.bns).some((p) => p.toUpperCase() === q.number.toUpperCase());
    const bnsBase = bnsParts(row.bns).some((p) => p.split('(')[0] === q.number.split('(')[0]);
    if (q.code !== 'bns' && ipcHit) return 3;
    if (q.code !== 'ipc' && bnsExact) return 3;
    if (q.code !== 'ipc' && bnsBase) return 2;
    return 0;
  }
  if (q.words.length >= 2) {
    const hay = `${row.title} ${row.note}`.toLowerCase();
    return q.words.split(/\s+/).every((w) => hay.includes(w)) ? 1 : 0;
  }
  return 0;
}

export default function Converter() {
  const [rows, setRows] = useState<Row[]>([]);
  const [laws, setLaws] = useState<Record<string, LawRecord>>({});
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetch('/api/proxy/law-map'), fetch('/api/proxy/laws')])
      .then(async ([mapRes, lawsRes]) => {
        if (!mapRes.ok) throw new Error('law-map');
        setRows(await mapRes.json());
        if (lawsRes.ok) {
          const list: LawRecord[] = await lawsRes.json();
          setLaws(Object.fromEntries(list.map((l) => [l.section_id, l])));
        }
      })
      .catch(() => setError('Could not load the conversion table. Check that the API is running on port 8000.'));
  }, []);

  const parsed = useMemo(() => parseQuery(query), [query]);
  const results = useMemo(() => {
    if (!query.trim()) return rows;
    return rows
      .map((row) => ({ row, score: matches(row, parsed) }))
      .filter((r) => r.score > 0)
      .sort((a, b) => b.score - a.score)
      .map((r) => r.row);
  }, [rows, query, parsed]);

  const top = query.trim() && results.length > 0 && parsed.number ? results[0] : null;
  const topLaw = top?.section_id ? laws[top.section_id] : null;

  return (
    <section className={`${styles.panel} reveal`} style={{ '--i': 1 } as React.CSSProperties}>
      <label className="field-label" htmlFor="q">
        Section number or offence
      </label>
      <input
        id="q"
        className={`field mono ${styles.search}`}
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="e.g. IPC 420, BNS 106, cheating"
        autoComplete="off"
        autoFocus
      />
      <div className={styles.quick}>
        <span>Common:</span>
        {QUICK.map((n) => (
          <button key={n} type="button" className={`mono ${styles.quickBtn}`} onClick={() => setQuery(`IPC ${n}`)}>
            {n}
          </button>
        ))}
      </div>

      {error && <p className="inline-error">{error}</p>}

      {top && (
        <div className={styles.answer} aria-live="polite">
          <div className={styles.answerCodes}>
            <span className="mono">{top.ipc ? `IPC ${top.ipc}` : 'New in BNS'}</span>
            <span className={styles.arrow} aria-hidden="true">
              →
            </span>
            <span className={`mono ${styles.answerBns}`}>{top.bns ? `BNS ${top.bns}` : 'Not in BNS'}</span>
          </div>
          <p className={styles.answerTitle}>{top.title}</p>
          {top.note && <p className={styles.answerNote}>{top.note}</p>}
          {topLaw && (
            <dl className={styles.answerFacts}>
              <div>
                <dt>Punishment</dt>
                <dd>{topLaw.max_punishment}</dd>
              </div>
              <div>
                <dt>Bail</dt>
                <dd>{topLaw.bailable ? 'Bailable' : 'Non-bailable'}</dd>
              </div>
              <div>
                <dt>Arrest</dt>
                <dd>{topLaw.cognizable ? 'Cognizable' : 'Non-cognizable'}</dd>
              </div>
            </dl>
          )}
          {topLaw && !topLaw.in_force && <p className={styles.answerWarn}>Not yet in force.</p>}
        </div>
      )}

      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">IPC</th>
              <th scope="col">BNS</th>
              <th scope="col">Offence</th>
            </tr>
          </thead>
          <tbody>
            {results.map((row) => {
              const key = `${row.ipc}-${row.bns}`;
              const law = row.section_id ? laws[row.section_id] : null;
              const expandable = Boolean(row.note || law);
              const isOpen = open === key;
              return (
                <tr
                  key={key}
                  className={`${expandable ? styles.clickable : ''} ${isOpen ? styles.openRow : ''}`}
                  onClick={() => expandable && setOpen(isOpen ? null : key)}
                >
                  <td className="mono">{row.ipc ?? <span className={styles.none}>new</span>}</td>
                  <td className="mono">{row.bns ?? <span className={styles.none}>none</span>}</td>
                  <td>
                    <span className={styles.rowTitle}>
                      {row.title}
                      {row.note && !isOpen && <span className={styles.changed}>changed</span>}
                      {law && <span className={styles.inData}>in analysis</span>}
                    </span>
                    {isOpen && (
                      <div className={styles.detail}>
                        {row.note && <p>{row.note}</p>}
                        {law && (
                          <p>
                            <strong>Punishment:</strong> {law.max_punishment}.{' '}
                            {law.bailable ? 'Bailable' : 'Non-bailable'},{' '}
                            {law.cognizable ? 'cognizable' : 'non-cognizable'}.
                          </p>
                        )}
                        {law?.simplified && <p className={styles.plain}>{law.simplified}</p>}
                      </div>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {rows.length > 0 && results.length === 0 && (
          <p className={styles.noResults}>No section matches &ldquo;{query}&rdquo;.</p>
        )}
      </div>
      <p className="field-help">
        {rows.length > 0 && `${results.length} of ${rows.length} sections. `}
        Rows marked <em>in analysis</em> can be cited by the case analyzer.
      </p>
    </section>
  );
}
