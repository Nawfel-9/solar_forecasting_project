/** French labels for the figures. The build stops if a label has no translation. */
const labels: Record<string, string> = {
  // 1
  History: 'Historique', Forecast: 'Prévision', Simulation: 'Simulation',
  'Solar power, every hour': 'Puissance solaire, par heure', '2009–2023, from irradiance': '2009–2023, selon l’irradiance',
  'Consumption and cost, every week': 'Consommation et coût, par semaine', '2010–2023, New York City': '2010–2023, New York',
  'last 168 h': '168 h', 'all weeks': 'tout', attention: 'attention', 'Bidirectional LSTM': 'LSTM bidirectionnel',
  '12 hours at a time, repeated': '12 heures à la fois, répété', 'SARIMA, one per series': 'SARIMA, un par série',
  'week to week': 'par semaine', 'year to year': 'par année', 'One balance for each hour': 'Un bilan pour chaque heure',
  'panels, capacity, efficiency, tariff': 'taille, rendement, tarif', 'Net savings': 'Économies nettes',
  'bill without solar − bill with solar': 'facture sans solaire − avec solaire',
  // 2
  'Light on the panel': 'Lumière reçue', direct: 'directe', 'scattered by the sky': 'diffusée par le ciel',
  'reflected by the ground': 'réfléchie par le sol', 'Light to power': 'De la lumière à la puissance',
  'light on the panel': 'lumière sur le panneau', 'direct + scattered + reflected, W/m²': 'directe + diffusée + réfléchie, W/m²',
  'cell temperature': 'température de cellule', 'warmer with more light and warmer air, °C': 'monte avec la lumière et l’air ambiant, °C',
  'electrical power': 'puissance électrique', 'loses 0.37% per °C above 25 °C, W': 'perd 0,37 % par °C au-dessus de 25 °C, W',
  '7.5 MW reference plant: 10,000 × 750 W panels': 'centrale de 7,5 MW : 10 000 panneaux de 750 W',
  // 3
  'Hour as a number': 'L’heure comme nombre', 'one hour apart, but 23 units away': 'une heure d’écart, mais 23 unités',
  'Hour as a point on a circle': 'L’heure comme point sur un cercle', neighbours: 'voisines',
  // 4
  'One monthly bill': 'Une facture mensuelle', March: 'mars', 'Random shares': 'Parts aléatoires', 'sum = 100%': 'somme = 100 %', 'Weekly values': 'Valeurs hebdomadaires',
  // 5
  Solar: 'Solaire', hourly: 'par heure', 'training, 68%': 'entraînement, 68 %', 'validation, 12%': 'validation, 12 %', 'test, 20%': 'test, 20 %',
  Demand: 'Demande', weekly: 'par semaine', 'all 702 weeks used for training': 'les 702 semaines servent à l’entraînement',
  'forecast starts': 'début prévision', 'gap crossed first': 'écart à franchir',
  // 6
  'read upwards': 'lire vers le haut', Input: 'Entrée', 'one week of history': 'une semaine passée', power: 'puissance',
  'hour, sin': 'heure, sin', 'hour, cos': 'heure, cos', 'day of year, sin': 'jour, sin', 'day of year, cos': 'jour, cos',
  '168 h ago': 'il y a 168 h', now: 'maintenant', Bidirectional: 'LSTM', LSTM: 'bidirectionnel',
  'reads backwards': 'lecture arrière', 'reads forwards': 'lecture avant', Attention: 'Attention', 'weight of each hour': 'poids de chaque heure',
  '97% of the weight is on the first four hours,': '97 % du poids est sur les quatre premières heures,', 'where the backward pass ends': 'là où finit la lecture arrière',
  'weighted sum': 'somme pondérée', 'Context vector': 'Vecteur de contexte', '64 numbers': '64 nombres', 'linear layer': 'couche linéaire',
  Output: 'Sortie', 'next 12 hours': '12 heures suivantes', '12 power values': '12 puissances',
  // 7
  'end of the history': 'fin de l’historique', 'input window': 'fenêtre d’entrée', '12 new hours': '12 nouvelles heures', 'become input': 'deviennent l’entrée',
  'the window moves 12 h per pass': 'la fenêtre avance de 12 h par passage',
  // 8
  Generation: 'Production', 'already hourly, MW': 'déjà horaire, MW', Consumption: 'Consommation', 'weekly kWh ÷ 168': 'kWh par semaine ÷ 168',
  Price: 'Prix', 'weekly $ ÷ weekly kWh': '$ ÷ kWh de la semaine', '7 June 2024': '7 juin 2024', '28 June': '28 juin',
  'one hour = one row of the simulation': 'une heure = une ligne de la simulation',
  // 9
  imported: 'importée', 'used on site': 'autoconsommée', exported: 'exportée', demand: 'demande', solar: 'solaire',
  'New York time, 20 June 2024': 'heure de New York, 20 juin 2024', 'Each hour is priced': 'Chaque heure a un prix',
  'avoids buying at the grid price': 'évite un achat au prix du réseau', 'sold at the export tariff, $0.05': 'vendue au tarif d’export, 0,05 $',
  'bought at the grid price, $0.17': 'achetée au prix du réseau, 0,17 $',
  // 10–13
  'June 2022': 'Juin 2022', 'December 2022': 'Décembre 2022', simulated: 'simulée', 'predicted, MW': 'prévue, MW',
  Jan: 'janv.', Mar: 'mars', May: 'mai', Jul: 'juil.', Sep: 'sept.', Nov: 'nov.',
  'MWh per day': 'MWh par jour', 'simulated day': 'jour simulé', predicted: 'prévision',
  'Consumption, million kWh per week': 'Consommation, millions de kWh/semaine', 'Cost, million $ per week': 'Coût, millions de $/semaine',
  'known to the model': 'connu du modèle', 'held out, 52 weeks': '52 semaines cachées', data: 'données', forecast: 'prévision', '95% interval': 'intervalle à 95 %',
  'Where the energy goes, GWh per year': 'Destination de l’énergie, GWh par an', 'Net savings, million $ per year': 'Économies nettes, millions de $ par an',
  'if nothing were exported': 'si rien n’était exporté', 'installed capacity, MW': 'puissance installée, MW',
};
const same = /^(?:[a-c]|[GTP]|sin|cos|k?Wh?|MW|kWh, \$|\d+ h|SARIMA)$/;
const patterns: [RegExp, string][] = [[/^week (\d)$/, 'sem. $1'], [/^day (\d)$/, 'jour $1'], [/^Pass (\d)$/, 'Passage $1'], [/^(\d+)%$/, '$1 %']];

export function translateArt(html: string, n: number) {
  return html.replace(/>([^<>]+)</g, (all, text: string) => {
    const s = text.trim();
    if (!/[A-Za-z%]/.test(s) || same.test(s)) return all;
    const p = patterns.find(([re]) => re.test(s));
    const t = labels[s] ?? (p && s.replace(p[0], p[1]));
    if (!t) throw new Error(`Figure ${n}: no French label for "${s}"`);
    return `>${t.replace(/ (%|°C|:)/g, '\u00a0$1')}<`;
  });
}

export const altFr: Record<number, string> = {
  1: 'Vue d’ensemble : l’historique solaire passe par un LSTM, celui de la demande par SARIMA, et les deux prévisions se rejoignent dans un bilan horaire qui donne les économies nettes.',
  2: 'La lumière atteint le panneau directement, diffusée par le ciel et réfléchie par le sol. Le total donne la température des cellules, puis la puissance électrique.',
  3: 'Sur une ligne, 23 h et 0 h sont éloignées. Sur un cercle, elles sont voisines.',
  4: 'Une facture mensuelle est divisée en quatre ou cinq valeurs hebdomadaires dont les proportions aléatoires totalisent le mois.',
  5: 'Les données solaires couvrent 2009 à 2023, divisées en entraînement, validation et test. La demande s’arrête en juin 2023 et sa prévision doit d’abord franchir un écart.',
  6: 'Réseau de bas en haut : une semaine de cinq signaux, un LSTM bidirectionnel, les poids d’attention, un vecteur de contexte et douze heures prévues.',
  7: 'Trois passages. Chacun prévoit douze heures, les ajoute à son entrée et avance la fenêtre de douze heures.',
  8: 'Puissance solaire horaire, consommation et prix hebdomadaires sur un même axe horaire, pour trois semaines de juin 2024.',
  9: 'Une journée de juin. Le solaire couvre la demande jusqu’à sa limite, l’excédent est exporté et le reste est importé.',
  10: 'Puissance simulée et prévue pour une semaine de juin et une de décembre 2022. Le modèle suit la forme du jour, mais pas les jours nuageux.',
  11: 'Énergie quotidienne en 2021 : des jours simulés dispersés autour d’une courbe prévue lisse qui garde la forme de l’année.',
  12: 'Les prévisions SARIMA sur 52 semaines cachées suivent le pic d’été de la consommation et du coût, avec un large intervalle à 95 %.',
  13: 'Toute l’énergie solaire est autoconsommée jusqu’à environ 150 MW. Au-delà, l’export augmente et chaque mégawatt rapporte moins.',
};
