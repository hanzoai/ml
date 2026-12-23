import './global.css';
import { RootProvider } from '@hanzo/docs-ui/provider';
import type { ReactNode } from 'react';

export const metadata = {
  title: { template: '%s | Hanzo ML', default: 'Hanzo ML & Kernel DSL' },
  description: 'Pure-Rust ML runtime, orthogonal Zen 6/7/8 GPU DSL, PQ2_0 quantization, and SSD expert streaming.',
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="antialiased">
        <RootProvider>{children}</RootProvider>
      </body>
    </html>
  );
}
