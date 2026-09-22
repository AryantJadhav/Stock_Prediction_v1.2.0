import { Component, type ErrorInfo, type ReactNode } from 'react'

/** A crash in one screen should say so and offer a way out, not leave a blank page. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  override state: { error: Error | null } = { error: null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  override componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('UI crashed', error, info.componentStack)
  }

  override render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="crash" role="alert">
        <h2>Something went wrong on this screen.</h2>
        <p>{this.state.error.message}</p>
        <button type="button" className="btn" onClick={() => location.reload()}>Reload</button>
      </div>
    )
  }
}
