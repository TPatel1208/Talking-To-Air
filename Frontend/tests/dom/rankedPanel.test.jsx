import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

vi.mock('plotly.js-dist-min', () => ({ default: {} }))
vi.mock('react-plotly.js/factory', () => ({
  default: () => ({ data, layout }) => <div data-testid="plot">{data.map(t => t.name).join('|')}{layout.xaxis.title.text}</div>,
}))

const { default: RankedPanel } = await import('../../src/components/RankedPanel.jsx')
const { default: ArtifactMessage } = await import('../../src/components/ArtifactMessage.jsx')
const { default: CardPreview } = await import('../../src/components/CardPreview.jsx')

const payload = {
  type: 'ranked', variable: 'ozone', units: 'ppm', values: [0.09, 0.05, 0.04], dates: ['2023-06-07', '2023-06-01', '2023-06-02'],
  highlighted: [{ date: '2023-06-07', value: 0.09, position: 1 }], reference: { label: '99th percentile', value: 0.08 },
}

describe('ranked days', () => {
  it('draws the days and says how the event days rank', () => {
    render(<RankedPanel payload={payload} />)
    expect(screen.getByTestId('plot')).toHaveTextContent('Other day (2)|Event day (1), with date and rank among these days')
    expect(screen.getByText(/1 event day among 3 days; the highest, Jun 7, 2023, ranks 1st of them\./)).toBeInTheDocument()
  })

  it('says when there is nothing to rank', () => {
    render(<RankedPanel payload={{ type: 'ranked', values: [] }} />)
    expect(screen.getByText('This chart has no days to rank.')).toBeInTheDocument()
  })

  it('has an artifact card and a card preview', () => {
    render(<ArtifactMessage artifact={{
      id: 'a', type: 'ranked', title: 'Ozone', metadata: { variable: 'ozone', units: 'ppm', day_count: 3, event_days: ['2023-06-07'], reference: payload.reference },
    }} />)
    expect(screen.getByText('Ranked days')).toBeInTheDocument()
    expect(screen.getByText('0.08 ppm')).toBeInTheDocument()
    const { container } = render(<CardPreview item={{ kind: 'chart', data: payload }} />)
    expect(container.querySelectorAll('circle')).toHaveLength(3)
    expect(container.querySelectorAll('path')).toHaveLength(1)
  })
})
