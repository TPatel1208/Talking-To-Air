import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

// The map itself needs WebGL; these tests read the text around it.
vi.mock('maplibre-gl', () => ({ Map: vi.fn(), NavigationControl: vi.fn(), Popup: vi.fn() }))

const { default: MapLibrePolygonPanel } = await import('../../src/components/MapLibrePolygonPanel.jsx')
const { default: PointLegend } = await import('../../src/components/PointLegend.jsx')

vi.stubGlobal('fetch', () => new Promise(() => {}))

const fires = points => ({
  type: 'polygon_map', polygons: [], feature_count: 0, bounds: [-125, 32, -114, 42],
  overlays: { points: { style: 'fires', points, legend: { title: 'Fire age', entries: [{ label: 'Under 1 hour', color: '#7f0000' }] } } },
})

describe('map points', () => {
  it('shows the legend title and entries, and nothing without one', () => {
    const { container, rerender } = render(<PointLegend chart={fires([])} />)
    expect(screen.getByText('Fire age')).toBeInTheDocument()
    expect(screen.getByText('Under 1 hour')).toBeInTheDocument()
    rerender(<PointLegend chart={{}} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('says when there are no fire detections instead of no polygons', () => {
    render(<MapLibrePolygonPanel payload={fires([])} />)
    expect(screen.getByText(/No fire detections in this area and period/)).toBeInTheDocument()
    expect(screen.queryByText('This map has no polygons.')).not.toBeInTheDocument()
  })

  it('shows neither line for a map with detections', () => {
    render(<MapLibrePolygonPanel payload={fires([{ id: 'f1', lat: 34, lon: -118 }])} />)
    expect(screen.queryByText(/No fire detections|no polygons/)).not.toBeInTheDocument()
  })
})
