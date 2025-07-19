let model = null;
const form = document.getElementById("form");
const result = document.getElementById("result");

fetch("model.json")
  .then((r) => r.json())
  .then((data) => {
    model = data;
    for (const select of form.querySelectorAll("select")) {
      select.add(new Option("I don't know", ""));
      const values = Object.keys(model.columns[select.name]).filter((v) => v !== "?");
      for (const v of values.sort()) select.add(new Option(v, v));
    }
  })
  .catch(() => {
    document.getElementById("probability").textContent = "Could not load model.json";
    result.hidden = false;
  });

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!model) return;
  const fields = Object.fromEntries(new FormData(form));
  const { probability, words } = score(model, fields.subject, fields);
  const percent = (x) => Math.round(100 * x) + " %";

  document.getElementById("probability").textContent =
    `Estimated chance of a single bid: ${percent(probability)}`;
  document.getElementById("alert").textContent =
    probability >= model.threshold
      ? `Above the alert threshold (${percent(model.threshold)}).`
      : `Below the alert threshold (${percent(model.threshold)}).`;

  const list = document.getElementById("words");
  list.textContent = "";
  const heaviest = Object.entries(words).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  for (const [word, weight] of heaviest.slice(0, 8)) {
    const item = document.createElement("li");
    item.textContent = `${word}  ${weight > 0 ? "+" : ""}${weight.toFixed(2)}`;
    list.append(item);
  }
  result.hidden = false;
});
