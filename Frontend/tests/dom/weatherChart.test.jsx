import { render, screen } from '@testing-library/react'
import { expect, test } from 'vitest'
import WeatherChartPanel from '../../src/components/WeatherChartPanel.jsx'

const payload = {
  type: 'weather_chart', title: '850 mb upper-air chart', valid_time: '2023-06-25T12:00Z', caption: 'How to read it',
  attribution: 'Chart: NOAA', image: { media_type: 'image/png', data: 'AAAA' },
  provenance: { source_url: 'https://www.spc.noaa.gov/obswx/maps/850_230625_12.gif' },
}

test('the stored picture is shown with its key, credit and original', () => {
  render(<WeatherChartPanel payload={payload} />)
  expect(screen.getByRole('img', { name: '850 mb upper-air chart' }).getAttribute('src')).toBe('data:image/png;base64,AAAA')
  expect(screen.getByText('How to read it')).toBeTruthy()
  expect(screen.getByText('Download image').getAttribute('download')).toBe('850mb-chart-2023-06-25-12.png')
  expect(screen.getByText('Original at NOAA').getAttribute('href')).toBe(payload.provenance.source_url)
})

test('a chart without its picture says so', () => {
  render(<WeatherChartPanel payload={{ ...payload, image: null }} />)
  expect(screen.getByRole('alert')).toBeTruthy()
  expect(screen.queryByText('Download image')).toBeNull()
})
