// How the Discover/Jobs panel shares the right side with the artifact pane.
// While true, opening the artifact pane folds the panel to its icon rail;
// the user can reopen it beside the pane. Set false to leave it as it was.
export const FOLD_RIGHT_PANEL_WHEN_PANE_OPENS = true

// The right panel's tab once the artifact pane has just opened.
export function rightTabWhenPaneOpens(tab, fold = FOLD_RIGHT_PANEL_WHEN_PANE_OPENS) {
  return fold ? null : tab
}

// Whether the artifact pane is showing: an output is focused or compare is on.
export function isPaneOpen(focusedOutput, compareMode) {
  return Boolean(focusedOutput) || compareMode === 'active'
}
