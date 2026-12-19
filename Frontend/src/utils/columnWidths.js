// The fixed widths of the layout's columns, in px, read by the components that
// draw them and by the fit check below.
import { PANE_MIN_WIDTH } from './artifactPaneSize.js'

export const SIDEBAR_WIDTH = 232
export const SIDEBAR_COLLAPSED_WIDTH = 60
export const CHAT_MIN_WIDTH = 360
export const RIGHT_RAIL_WIDTH = 44
export const RIGHT_PANEL_WIDTH = 308

// Whether the chat and the artifact pane both fit at their floors beside the
// sidebar and the right panel (or its rail) in a row this wide.
export function paneFitsBeside({ rowWidth, sidebarCollapsed = false, rightPanelOpen = false }) {
  const sidebar = sidebarCollapsed ? SIDEBAR_COLLAPSED_WIDTH : SIDEBAR_WIDTH
  const right = rightPanelOpen ? RIGHT_PANEL_WIDTH : RIGHT_RAIL_WIDTH
  return rowWidth >= sidebar + CHAT_MIN_WIDTH + PANE_MIN_WIDTH + right
}
