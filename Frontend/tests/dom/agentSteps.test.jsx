import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import AgentSteps from '../../src/components/AgentSteps'

function call(stage, label, status, startedAt, endedAt) {
  return { stage, label, message: '', detail: null, step: null, status, startedAt, endedAt }
}

const activity = {
  runs: [{
    runId: 'run-ex-1', kind: 'explore', title: 'Exploration: Ozone near the coast',
    name: null, objective: 'Ozone near the coast', status: 'done',
    calls: [
      call('sources.areas.resolve', 'Resolving the area', 'done', 0, 400),
      call('sources.satellite.search', 'Searching datasets', 'done', 400, 1600),
      call('sources.satellite.get_data', 'Retrieving satellite data', 'done', 1600, 5000),
      call('render.map', 'Drawing a map', 'done', 5000, 6000),
    ],
  }],
  lanes: [],
  calls: [call('search', 'Searching', 'failed', 0, 2500)],
}

describe('AgentSteps', () => {
  it('renders nothing without calls', () => {
    const { container } = render(<AgentSteps activity={{ runs: [], lanes: [], calls: [] }} />)
    expect(container).toBeEmptyDOMElement()
    const { container: none } = render(<AgentSteps activity={undefined} />)
    expect(none).toBeEmptyDOMElement()
  })

  it('starts collapsed and expands to list the calls in order', async () => {
    render(<AgentSteps activity={activity} />)
    const toggle = screen.getByRole('button', { name: /Exploration: Ozone near the coast.*4 steps/ })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    const panel = document.getElementById(toggle.getAttribute('aria-controls'))
    expect(panel).not.toBeVisible()

    await userEvent.click(toggle)

    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(panel).toBeVisible()
    const rows = within(panel).getAllByRole('listitem')
    expect(rows.map(row => row.textContent)).toEqual([
      expect.stringContaining('Resolving the area'),
      expect.stringContaining('Searching datasets'),
      expect.stringContaining('Retrieving satellite data'),
      expect.stringContaining('Drawing a map'),
    ])
    expect(within(rows[1]).getByText('sources.satellite.search')).toBeInTheDocument()
    expect(within(rows[1]).getByText('1.2 s')).toBeInTheDocument()
    expect(within(rows[1]).getByRole('img', { name: 'Done' })).toBeInTheDocument()
  })

  it('shows the failed state on the turn\'s own steps', async () => {
    render(<AgentSteps activity={activity} />)
    const toggle = screen.getByRole('button', { name: /Agent steps.*1 step.*failed/ })
    await userEvent.click(toggle)
    const panel = document.getElementById(toggle.getAttribute('aria-controls'))
    expect(within(panel).getByRole('img', { name: 'Failed' })).toBeInTheDocument()
    expect(within(panel).getByText('2.5 s')).toBeInTheDocument()
  })

  it('renders expanded while live', () => {
    render(<AgentSteps activity={activity} live />)
    for (const toggle of screen.getAllByRole('button')) {
      expect(toggle).toHaveAttribute('aria-expanded', 'true')
    }
    expect(screen.getByText('sources.satellite.get_data')).toBeVisible()
  })
})
