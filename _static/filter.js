function setupCatalog() {
  const field = document.querySelector('#param-filter')
  const article = document.querySelector('.design-map')
  if (!field && !article) return

  const links = [...document.querySelectorAll('.api-nav a[href^="#"]')]
  const items = links.map(link => ({
    link, target: document.getElementById(decodeURIComponent(link.hash.slice(1)))
  })).filter(item => item.target)
  const count = document.querySelector('#param-count')
  const families = new Map()
  const blocks = [...document.querySelectorAll('.ref-block')].map(block => {
    const heading = block.closest('section').querySelector('h3')
    const group = block.dataset.group
    const family = block.closest('section').parentElement.querySelector('h2')
    families.set(group, family)
    family.classList.add('ref-family')
    heading.classList.add('ref-heading')
    const rows = [...block.querySelectorAll('.ref-entry')].map(row => {
      const text = [...row.querySelectorAll('a,small,code,.meaning')].map(el => el.textContent).join(' ')
      return { row, text: text.toLowerCase() }
    })
    const names = [group, family.textContent, heading.textContent, block.dataset.topic]
    return { block, rows, heading, group, title: names.join(' ').toLowerCase() }
  })
  const total = blocks.reduce((sum, item) => sum + item.rows.length, 0)
  function filter() {
    const query = field.value.trim().toLowerCase()
    if (query && active) {
      active.classList.remove('current-topic')
      active.removeAttribute('aria-current')
      active = undefined
    }
    document.documentElement.classList.toggle('api-filtering', Boolean(query))
    const terms = query.split(/\s+/)
    const exactGroup = [...families.keys()].find(group => group.toLowerCase() === query)
    let visible = 0
    const found = new Set()
    for (const { block, rows, heading, group, title } of blocks) {
      let matches = 0
      for (const { row, text } of rows) {
        row.hidden = exactGroup ? group !== exactGroup :
          !terms.every(term => text.includes(term) || title.includes(term))
        if (!row.hidden) matches++
      }
      visible += matches
      if (matches) found.add(group)
      block.toggleAttribute('data-hide', !matches)
      heading.hidden = !matches
      for (const part of block.querySelectorAll('.ref-snippet,.flow,.ref-brief')) {
        part.hidden = matches < rows.length
      }
    }
    families.forEach((heading, group) => { heading.hidden = !found.has(group) })
    count.textContent = visible ? visible + ' of ' + total + ' entries' : 'No matches. Try another name.'
  }
  function showTarget() {
    if (field?.value) {
      field.value = ''
      filter()
    }
  }
  function expand(link) {
    const group = link.closest('details')
    if (group) group.open = true
  }
  let active
  function mark() {
    if (field?.value.trim()) return
    const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2
    const selected = atEnd && items.find(({link}) => link.hash === location.hash)
    const next = selected && selected.target.getBoundingClientRect().top >= 0
      ? selected.link
      : items.filter(({target}) => target.getBoundingClientRect().top < 166).at(-1)?.link
    if (active === next) return
    active?.classList.remove('current-topic')
    active?.removeAttribute('aria-current')
    active = next
    if (!active) return
    active.classList.add('current-topic')
    active.setAttribute('aria-current', 'location')
    expand(active)
  }
  function reveal() {
    showTarget()
    const target = document.getElementById(location.hash.slice(1))
    const topic = target?.closest('.ref-block')?.dataset.topic
    const item = items.find(item => item.target === target || item.link.hash === '#' + topic)
    if (item) expand(item.link)
    mark()
  }
  if (field) {
    field.addEventListener('input', filter)
    filter()
  }
  links.forEach(link => link.addEventListener('click', showTarget))
  window.addEventListener('scroll', mark, { passive: true })
  window.addEventListener('hashchange', reveal)
  reveal()
}
document.addEventListener("DOMContentLoaded", setupCatalog)

function setupStagePicker() {
  const select = document.getElementById('stage-choice')
  if (!select) return
  const choices = {
    offspring: ['("offspring",)', 'A promising or uncertain child gets a real score. Parent selection stays unchanged.'],
    parent: ['("parent",)', 'The engine compares parents on current data and verifies the winner. Children bypass screening.'],
    both: ['("offspring", "parent")', 'The parent and offspring models learn separately. Each has its own real-evaluation quota.'],
    refinement: ['("refinement",)', 'Optimize a child once and reuse the result on an eligible match. No KNN predictions or screening.']
  }
  const code = document.getElementById('stage-code')
  const copy = document.getElementById('stage-copy')
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent)
      copy.textContent = 'Copied'
    } catch {
      window.getSelection().selectAllChildren(code)
      copy.textContent = 'Code selected'
    }
    setTimeout(() => { copy.textContent = 'Copy code' }, 1800)
  })
  function update() {
    copy.textContent = 'Copy code'
    const [stages, effect] = choices[select.value]
    code.textContent = `from eidossr import EidosRegressor

stages = ${stages}
model = EidosRegressor(
    search_surrogate_enabled=True,
    search_surrogate_stages=stages,
)`
    document.getElementById('stage-effect').textContent = effect
  }
  select.addEventListener('change', update)
  update()
}
document.addEventListener('DOMContentLoaded', setupStagePicker)
