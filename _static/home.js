const menu = document.querySelector(".menu");
const navigation = document.querySelector("#navigation");
function setMenu(open) {
  menu.setAttribute("aria-expanded", String(open));
  navigation.classList.toggle("open", open);
}
menu.addEventListener("click", () => setMenu(menu.getAttribute("aria-expanded") !== "true"));
const query = document.querySelector("#query");
document.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    setMenu(false);
    query.blur();
  }
  if (event.key === "/" && event.target !== query && !event.metaKey && !event.ctrlKey) {
    event.preventDefault();
    query.focus();
  }
});
document.addEventListener("click", event => {
  if (!event.target.closest("header")) setMenu(false);
});
const copy = document.querySelector(".copy");
let feedback;
copy.addEventListener("click", async () => {
  const command = copy.querySelector("code");
  const status = copy.querySelector(".copied");
  try {
    await navigator.clipboard.writeText(command.textContent);
    status.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(command);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    status.textContent = "Select and copy";
  }
  clearTimeout(feedback);
  feedback = setTimeout(() => status.textContent = "", 1800);
});

// Plot the published fitted expression on a fixed scale for all three sliders.
const X = x => 238 + 65 * x;
const Y = y => 137 - 10.5 * y;
const axes = document.querySelector("#axes");
for (const y of [-3, 0, 3, 6, 9, 12]) {
  axes.insertAdjacentHTML("beforeend", `<path d="M43 ${Y(y)}H433" class="${y === 0 ? "zero" : ""}"/>
    <text x="29" y="${Y(y)+4}" text-anchor="end">${y}</text>`);
}
for (const x of [-3, -2, -1, 0, 1, 2, 3]) {
  axes.insertAdjacentHTML("beforeend", `<text x="${X(x)}" y="189" text-anchor="middle">${x}</text>`);
}
const controls = [...document.querySelectorAll(".control input")];
const curve = document.querySelector("#curve");
const point = document.querySelector("#point");
const drop = document.querySelector("#drop");

function update() {
  const [x0, , x2] = controls.map(control => {
    control.nextElementSibling.value = control.valueAsNumber.toFixed(2);
    return control.valueAsNumber;
  });
  const intercept = 2.4 * Math.cos(x2) - 0.5;
  const prediction = x0 ** 2 + intercept;
  // The quadratic Bezier describes the exact parabola over [-3, 3].
  curve.setAttribute("d", `M43 ${Y(9+intercept)} Q238 ${Y(intercept-9)} 433 ${Y(9+intercept)}`);
  point.setAttribute("cx", X(x0));
  point.setAttribute("cy", Y(prediction));
  drop.setAttribute("d", `M${X(x0)} ${Y(prediction)}V${Y(-3)}`);
  document.querySelector("#result").value = prediction.toFixed(2);
}
controls.forEach(control => control.addEventListener("input", update));
update();
