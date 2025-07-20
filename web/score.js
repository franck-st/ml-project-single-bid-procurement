// same computation as the Python code, tests/test_demo.py checks it

function tokenize(text, stopwords) {
  const clean = text.toLowerCase().replaceAll("œ", "oe").normalize("NFD").replace(/\p{Mn}/gu, "");
  const words = clean.match(/[a-z]+/g) || [];
  return words.filter((w) => w.length > 1 && !stopwords.includes(w));
}

function score(model, subject, fields) {
  // count the known words
  const counts = new Map();
  for (const word of tokenize(subject, model.stopwords)) {
    if (Object.hasOwn(model.words, word)) counts.set(word, (counts.get(word) || 0) + 1);
  }

  let norm = 0;
  for (const [word, n] of counts) norm += (n * model.words[word][0]) ** 2;
  norm = Math.sqrt(norm) || 1;

  let logOdds = model.bias;
  const words = {};
  for (const [word, n] of counts) {
    const [idf, weight] = model.words[word];
    words[word] = ((n * idf) / norm) * weight;
    logOdds += words[word];
  }

  // an empty field is "?", like in the training data
  for (const [name, weights] of Object.entries(model.columns)) {
    const value = fields[name] || "?";
    if (Object.hasOwn(weights, value)) logOdds += weights[value];
  }

  const numbers = {
    dureeMois: fields.dureeMois,
    log_population: fields.acheteur_population
      ? Math.log10(Number(fields.acheteur_population) + 1)
      : "",
  };
  for (const [name, { mean, std, weight }] of Object.entries(model.numbers)) {
    const value = numbers[name];
    if (value === "" || value === undefined) continue; // empty means average
    const z = Math.max(-3, Math.min(3, (Number(value) - mean) / std));
    logOdds += z * weight;
  }

  return { probability: 1 / (1 + Math.exp(-logOdds)), words };
}

if (typeof module !== "undefined") module.exports = { tokenize, score };
