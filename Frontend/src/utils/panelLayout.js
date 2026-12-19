// The widths below which the output panel stops being able to answer honestly.
// With no floor, a narrow viewport squeezes the panel (and its map) to 0 px,
// since the sidebar and the right panel are fixed-width.
//
// These are floors, not sizes. Above them the panel flexes.

// The scrub track's own floor. Below this an interactive control cannot
// honestly answer: 260 px over a 49-stop axis is 5.3 px per stop, which is the
// density the track was measured at (284 px) and already at the edge of
// usable -- the smallest empty run real TEMPO data produces is two stops, and
// at this width that is still ~11 px of hatching.
export const SCRUB_TRACK_MIN_WIDTH = 260

// What the output panel pads its content by, either side.
export const PANEL_PADDING_X = 22

// DERIVED, deliberately. The panel exists to contain the track, so its floor is
// the track's floor plus the padding around it rather than a second number
// chosen to look compatible. Two independently-chosen widths is how the inner
// one quietly stops fitting inside the outer one -- the same "one measurement,
// two homes" failure this codebase keeps meeting, in pixels instead of prose.
export const PANEL_MIN_WIDTH = SCRUB_TRACK_MIN_WIDTH + PANEL_PADDING_X * 2

// The shared height for top headers across adjacent panels (Chat, OutputPanel)
// so their bottom borders level seamlessly across the column seam.
export const PANEL_HEADER_HEIGHT = 56
