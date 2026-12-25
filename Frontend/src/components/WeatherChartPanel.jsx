/* A `weather_chart` chart: a finished picture from the Storm Prediction
 * Center, held in the payload and shown as published. */
export default function WeatherChartPanel({ payload }) {
  const { title, image, caption, attribution, valid_time: validTime } = payload
  const src = image?.data ? `data:${image.media_type || 'image/png'};base64,${image.data}` : null
  const sourceUrl = payload.provenance?.source_url
  const filename = ['850mb-chart', validTime?.slice(0, 13).replace('T', '-')].filter(Boolean).join('-')
  return <section>
    {title && <h3 style={{ fontWeight: 500, fontSize: 13, margin: '0 0 8px' }}>{title}</h3>}
    {src
      ? <img src={src} alt={title || 'Weather chart'} style={{ display: 'block', width: '100%', maxWidth: 1000, height: 'auto', borderRadius: 8 }} />
      : <p role="alert">The stored chart could not be shown.</p>}
    <p>{caption}</p>
    <p style={{ display: 'flex', flexWrap: 'wrap', gap: 16 }}>
      <span>{attribution}</span>
      {src && <a href={src} download={`${filename}.png`}>Download image</a>}
      {sourceUrl && <a href={sourceUrl} target="_blank" rel="noreferrer">Original at NOAA</a>}
    </p>
  </section>
}
