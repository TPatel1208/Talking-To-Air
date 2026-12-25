// The corners a map image source takes, clockwise from the top left, for
// bounds given as [west, south, east, north].
export function imageCorners([west, south, east, north]) {
  return [[west, north], [east, north], [east, south], [west, south]]
}

export function satelliteImageFilename(chart) {
  const satellite = (chart?.satellite || 'satellite').toLowerCase().replace(/[^a-z0-9]+/g, '-')
  return `${[satellite, 'true-color', chart?.date].filter(Boolean).join('-')}.png`
}
