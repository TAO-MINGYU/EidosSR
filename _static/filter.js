document.addEventListener("DOMContentLoaded", () => {
  const input = document.querySelector("#param-filter");
  if (!input) return;
  const rows = [...input.closest("section").querySelectorAll("tbody tr")];
  function filter() {
    const term = input.value.trim().toLowerCase();
    let count = 0;
    for (const row of rows) {
      row.hidden = !row.cells[0].textContent.toLowerCase().includes(term);
      if (!row.hidden) count++;
    }
    document.querySelector("#param-count").textContent = count + " of " + rows.length;
  }
  input.addEventListener("input", filter);
  filter();
});
