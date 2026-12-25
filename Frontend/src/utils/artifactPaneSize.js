import { PANEL_MIN_WIDTH } from './panelLayout.js'

// The artifact pane's container never gets narrower than the output panel's own floor.
export const PANE_MIN_WIDTH = PANEL_MIN_WIDTH

export const PANE_WIDTH_COMPARE = '62%'
export const PANE_WIDTH_DOCUMENT = '50%'
export const PANE_WIDTH_MAP = '55%'
export const PANE_WIDTH_PLOT = '48%'
export const PANE_WIDTH_ARTIFACT = '50%'
export const PANE_WIDTH_DEFAULT = '50%'
// Widened, the pane takes the whole centre and the chat column steps aside.
export const PANE_WIDTH_WIDENED = '100%'

const MAP_CHART_TYPES = new Set(['heatmap', 'heatmap_multi', 'smoke_map', 'polygon_map', 'satellite_image', 'weather_chart'])
const PLOT_CHART_TYPES = new Set(['timeseries', 'profile', 'ranked'])

// CSS width for the pane container: wide for maps and compare, narrower for
// plots, and the whole centre once the user widens it.
export function paneWidth({ kind, chartType, compareActive = false, widened = false } = {}) {
  if (widened) return PANE_WIDTH_WIDENED
  if (compareActive) return PANE_WIDTH_COMPARE
  if (kind === 'document') return PANE_WIDTH_DOCUMENT
  if (kind === 'chart') {
    if (MAP_CHART_TYPES.has(chartType)) return PANE_WIDTH_MAP
    if (PLOT_CHART_TYPES.has(chartType)) return PANE_WIDTH_PLOT
    return PANE_WIDTH_DEFAULT
  }
  if (kind === 'artifact') return PANE_WIDTH_ARTIFACT
  return PANE_WIDTH_DEFAULT
}
