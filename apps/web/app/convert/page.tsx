import type { Metadata } from 'next';
import SiteHeader from '../components/SiteHeader';
import Converter from './Converter';
import styles from './page.module.css';

export const metadata: Metadata = {
  title: 'IPC to BNS converter | NyayaLens',
  description:
    'Find the Bharatiya Nyaya Sanhita section that replaced an Indian Penal Code section, and what changed.',
};

export default function ConvertPage() {
  return (
    <div className={styles.page}>
      <SiteHeader current="convert" />
      <main className={styles.main}>
        <header className="reveal">
          <h1 className={styles.title}>IPC → BNS converter</h1>
          <p className={styles.lede}>
            The Bharatiya Nyaya Sanhita replaced the Indian Penal Code on 1 July 2024 and renumbered almost every
            offence. Type an old IPC number, a BNS number or an offence to see where it went and what changed.
          </p>
        </header>
        <Converter />
      </main>
      <footer className={styles.footer}>
        A quick reference, not a legal authority. Check the bare acts on{' '}
        <a href="https://www.indiacode.nic.in" target="_blank" rel="noreferrer">
          India Code
        </a>{' '}
        before relying on a row.
      </footer>
    </div>
  );
}
