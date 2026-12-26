document.addEventListener('DOMContentLoaded', () => {
  const menus = [...document.querySelectorAll('.site-links details')]
  function closeMenus(except) {
    for (const menu of menus) if (menu !== except) menu.open = false
  }
  for (const menu of menus) {
    menu.addEventListener('toggle', () => { if (menu.open) closeMenus(menu) })
  }
  document.addEventListener('click', e => closeMenus(e.target.closest('details')))
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return
    const open = menus.find(menu => menu.open)
    if (open) open.querySelector('summary').focus()
    closeMenus()
  })
  const root = document.documentElement
  const controls = [...document.querySelectorAll('.mode-control')]
  function showMode() {
    controls.forEach(button => button.setAttribute('aria-pressed', String(root.dataset.theme === 'dark')))
  }
  controls.forEach(button => button.addEventListener('click', () => {
    const value = root.dataset.theme === 'dark' ? 'light' : 'dark'
    root.dataset.mode = root.dataset.theme = value
    showMode()
    localStorage.setItem('mode', value)
    localStorage.setItem('theme', value)
  }))
  showMode()
  const panel = document.querySelector('.bd-sidebar-primary')
  panel?.querySelectorAll('a[href^="#"]').forEach(a => a.addEventListener('click', () => {
    const menu = a.closest('dialog[open]')
    if (!menu) return
    // PyData moves its sidebar back into the page after closing the dialog.
    menu.addEventListener('close', () => {
      document.getElementById(a.hash.slice(1))?.scrollIntoView({behavior:'instant'})
    }, {once:true})
    menu.close()
  }))
})
