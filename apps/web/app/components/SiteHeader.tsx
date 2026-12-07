import Link from 'next/link';

type Page = 'analyze' | 'convert' | 'results';

/** Wordmark plus navigation, shared by every page. */
export default function SiteHeader({ current }: { current: Page }) {
  return (
    <header className="site-header">
      <Link href="/" className="wordmark" aria-label="NyayaLens home">
        Nyaya<span>Lens</span>
      </Link>
      <nav className="site-nav" aria-label="Main">
        <Link href="/" aria-current={current === 'analyze' ? 'page' : undefined}>
          {current === 'results' ? 'New analysis' : 'Analyze'}
        </Link>
        <Link href="/convert" aria-current={current === 'convert' ? 'page' : undefined}>
          IPC → BNS
        </Link>
      </nav>
    </header>
  );
}
