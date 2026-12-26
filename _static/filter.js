function setupCatalog() {
  const field = document.querySelector('#param-filter')
  if (!field || field.dataset.ready) return
  field.dataset.ready = '1'
  const count = document.querySelector('#param-count')
  const blocks = [...document.querySelectorAll('.ref-block')].map(block => {
    const rows = [...block.querySelectorAll('.ref-entry')].map(row => {
      const text = [...row.querySelectorAll('a,small,code,.meaning')].map(el => el.textContent).join(' ')
      return { row, text: text.toLowerCase() }
    })
    const heading = block.closest('section')?.querySelector('h2') || block.previousElementSibling
    return { block, rows, heading, group: heading.textContent.toLowerCase() }
  })
  const total = blocks.reduce((sum, item) => sum + item.rows.length, 0)
  function filter() {
    document.documentElement.classList.toggle('api-filtering', Boolean(field.value.trim()))
    const terms = field.value.trim().toLowerCase().split(/\s+/)
    let visible = 0
    for (const { block, rows, heading, group } of blocks) {
      let matches = 0
      for (const { row, text } of rows) {
        row.hidden = !terms.every(term => text.includes(term) || group.includes(term))
        if (!row.hidden) matches++
      }
      visible += matches
      block.toggleAttribute('data-hide', !matches)
      heading.classList.add('ref-heading')
      heading.hidden = !matches
      block.querySelector('.ref-snippet').hidden = matches < rows.length
      block.querySelector('.flow').hidden = matches < rows.length
      block.querySelector('.ref-brief').hidden = matches < rows.length
    }
    count.textContent = visible ? visible + ' of ' + total + ' entries' : 'No matches. Try another name.'
  }
  field.addEventListener('input', filter)
  filter()
  const links = [...document.querySelectorAll('.api-nav a[href*="#"],.VPSidebar a[href*="api.html#"]')]
  function showTarget() {
    if (field.value) {
      field.value = ''
      filter()
    }
  }
  links.forEach(link => link.addEventListener('click',showTarget))
  function mark() {
    const current = blocks.filter(b => !b.heading.hidden && b.heading.getBoundingClientRect().top < 160).at(-1)
    links.forEach(link => {
      const active = current && link.hash === '#' + current.block.dataset.topic
      link.classList.toggle('current-topic',Boolean(active))
      if (active) link.setAttribute('aria-current', 'location')
      else link.removeAttribute('aria-current')
    })
  }
  window.addEventListener('scroll', mark, { passive: true })
  window.addEventListener('hashchange', showTarget)
  mark()
  return () => {
    document.documentElement.classList.remove('api-filtering')
    window.removeEventListener('scroll', mark)
    window.removeEventListener('hashchange', showTarget)
    links.forEach(link => link.removeEventListener('click', showTarget))
  }
}
document.addEventListener("DOMContentLoaded", setupCatalog)
