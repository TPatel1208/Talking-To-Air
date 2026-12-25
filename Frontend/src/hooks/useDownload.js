import { useState } from 'react'

// Runs one download option at a time. `busy` is the label of the file being prepared, or null; `error` is why the last
// one failed.
export function useDownload() {
  const [state, setState] = useState({ busy: null, error: '' })
  async function start(option) {
    if (state.busy) return
    setState({ busy: option.label, error: '' })
    try {
      await option.save()
      setState({ busy: null, error: '' })
    } catch (error) {
      setState({ busy: null, error: error.message || 'Download failed' })
    }
  }
  return { ...state, start }
}
