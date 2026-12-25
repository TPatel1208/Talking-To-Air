import { useEffect, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import maplibreWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import { fitSmokeMap, smokeMapStyle } from '../utils/hmsMap.js'
import { fetchTileConfig } from '../utils/mapTiles.js'
import { fetchUsStatesGeoJSON, isConusBounds } from '../utils/regionBorders.js'
import { imageCorners, satelliteImageFilename } from '../utils/satelliteImage.js'
import { loadThumbnail } from '../utils/thumbnailSource.js'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'

maplibregl.setWorkerUrl(maplibreWorkerUrl)

/* A `satellite_image` chart: the stored true-color image laid on the map,
 * under state borders and the outline of the area asked for. */
export default function SatelliteImagePanel({ payload }) {
  const container = useRef(null)
  const [image, setImage] = useState(null)
  const [failure, setFailure] = useState(null)
  const imageUrl = payload.overlay?.url
  const objectUrl = image?.source === payload ? image.objectUrl : null

  useEffect(() => {
    const failed = () => setFailure({ source: payload, message: 'The stored image could not be loaded.' })
    if (!imageUrl) {
      failed()
      return undefined
    }
    return loadThumbnail(`${API_BASE}${imageUrl}`, {
      fetcher: async url => {
        try {
          const response = await apiFetch(url)
          if (!response.ok) failed()
          return response
        } catch (error) {
          failed()
          throw error
        }
      },
      onLoad: loaded => setImage({ source: payload, objectUrl: loaded }),
    })
  }, [payload, imageUrl])

  useEffect(() => {
    if (!objectUrl) return undefined
    let map
    let observer
    let disposed = false
    const [west, south, east, north] = payload.overlay.bounds
    const bounds = [[west, south], [east, north]]

    fetchTileConfig().then(tileConfig => {
      if (disposed) return
      map = new maplibregl.Map({
        container: container.current, center: [(west + east) / 2, (south + north) / 2], zoom: 4,
        renderWorldCopies: false, style: smokeMapStyle(tileConfig),
      })
      map.addControl(new maplibregl.NavigationControl())
      let loaded = false
      observer = new ResizeObserver(() => {
        map.resize()
        if (loaded) fitSmokeMap(map, bounds, container.current)
      })
      observer.observe(container.current)
      map.once('style.load', () => {
        map.addSource('image', { type: 'image', url: objectUrl, coordinates: imageCorners(payload.overlay.bounds) })
        map.addLayer({ id: 'image', type: 'raster', source: 'image', paint: { 'raster-fade-duration': 0 } })
        if (payload.outline) {
          map.addSource('outline', { type: 'geojson', data: payload.outline })
          map.addLayer({ id: 'outline', type: 'line', source: 'outline', paint: { 'line-color': '#fde047', 'line-width': 1.6 } })
        }
        loaded = true
        map.resize()
        fitSmokeMap(map, bounds, container.current)
        if (isConusBounds(west, south, east, north)) {
          fetchUsStatesGeoJSON().then(states => {
            if (disposed || !states) return
            map.addSource('states', { type: 'geojson', data: states })
            map.addLayer(
              { id: 'states', type: 'line', source: 'states', paint: { 'line-color': '#ffffff', 'line-opacity': 0.75, 'line-width': 0.8 } },
              map.getLayer('outline') ? 'outline' : undefined,
            )
          })
        }
      })
    }).catch(error => {
      if (!disposed) setFailure({ source: payload, message: `Map unavailable: ${error.message}` })
    })

    return () => {
      disposed = true
      observer?.disconnect()
      map?.remove()
    }
  }, [payload, objectUrl])

  const sourceUrl = payload.provenance?.source_url
  return <section>
    {failure?.source === payload && <p role="alert">{failure.message}</p>}
    <div ref={container} aria-label={payload.title || 'Satellite image'} style={{ height: 480, minHeight: 300, width: '100%', minWidth: 0 }} />
    <p>{payload.caveat}</p>
    <p style={{ display: 'flex', flexWrap: 'wrap', gap: 16 }}>
      <span>{payload.attribution}</span>
      {objectUrl && <a href={objectUrl} download={satelliteImageFilename(payload)}>Download image</a>}
      {sourceUrl && <a href={sourceUrl} target="_blank" rel="noreferrer">Original at NASA</a>}
    </p>
  </section>
}
