import type { ReactNode } from 'react'

/** Small shared building blocks. Plain elements + classes: no component library. */

export function Panel({
  title,
  subtitle,
  actions,
  className = '',
  children,
}: {
  title?: string
  subtitle?: string
  actions?: ReactNode
  className?: string
  children: ReactNode
}) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <header className="panel-head">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <small>{subtitle}</small>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  )
}

export function Metric({ label, value, tone }: { label: string; value: string; tone?: 'up' | 'down' | 'flat' }) {
  return (
    <article className="metric">
      <small>{label}</small>
      <b className={tone && tone !== 'flat' ? tone : undefined}>{value}</b>
    </article>
  )
}

/** An inline message. `role="alert"` for problems so a screen reader announces them. */
export function Notice({ kind = 'info', children }: { kind?: 'info' | 'warn' | 'error' | 'ok'; children: ReactNode }) {
  return (
    <p className={`notice ${kind}`} role={kind === 'error' || kind === 'warn' ? 'alert' : 'status'}>
      {children}
    </p>
  )
}

export function Spinner({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="spinner" role="status" aria-live="polite">
      <i aria-hidden="true" />
      <span>{label}</span>
    </div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>
}
