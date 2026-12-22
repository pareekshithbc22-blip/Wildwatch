import { Component, type ReactNode } from 'react'

/** Keeps a failing widget from taking the result page down with it. */
export class SafeWidget extends Component<{ children: ReactNode; fallback?: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? (this.props.fallback ?? null) : this.props.children }
}
