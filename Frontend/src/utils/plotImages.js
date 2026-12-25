import Plotly from 'plotly.js-dist-min'

// Saves every plot drawn inside `root` as a PNG.
export async function savePlotImages(root, filename) {
  const plots = Array.from(root?.querySelectorAll?.('.js-plotly-plot') || [])
  if (!plots.length) throw new Error('No chart image available to export')
  await Promise.all(plots.map((plot, index) => Plotly.downloadImage(plot, {
    format: 'png',
    filename: plots.length > 1 ? `${filename}-${index + 1}` : filename,
    width: Math.max(plot.clientWidth || 900, 900),
    height: Math.max(plot.clientHeight || 500, 500),
    scale: 2,
  })))
}
