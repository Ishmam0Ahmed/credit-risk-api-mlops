// Browser/Node port of the serving path: contract fields -> features -> LightGBM trees -> policy,
// plus TreeSHAP reason codes and PSI drift. Mirrors src/credit_risk/{features,model,policy,drift,
// web_export}.py; tests/test_web_export.py runs this file under Node and compares every number.

const K_ZERO = 1e-35;

export function buildFeatures(model, a) {
  const num = (v) => (v === null || v === undefined || v === "" ? NaN : Number(v));
  const f = {};
  const e = [num(a.ext_source_1), num(a.ext_source_2), num(a.ext_source_3)];
  const pres = e.map((x) => !Number.isNaN(x));
  const nPres = pres.filter(Boolean).length;
  const filled = e.map((x, i) => (pres[i] ? x : 0));
  f.ext_source_1 = e[0]; f.ext_source_2 = e[1]; f.ext_source_3 = e[2];
  f.ext_mean = nPres > 0 ? (filled[0] + filled[1] + filled[2]) / nPres : NaN;
  f.ext_min = nPres > 0 ? Math.min(...e.map((x, i) => (pres[i] ? x : Infinity))) : NaN;
  const w = model.ext_weights;
  const den = (pres[0] ? w[0] : 0) + (pres[1] ? w[1] : 0) + (pres[2] ? w[2] : 0);
  const numr = filled[0] * w[0] + filled[1] * w[1] + filled[2] * w[2];
  f.ext_weighted = den > 0 ? numr / den : NaN;
  f.ext_missing = 3 - nPres;
  const ratio = (x, y) => { const r = x / y; return Number.isFinite(r) ? r : NaN; };
  f.credit_amount = num(a.credit_amount); f.annuity = num(a.annuity);
  f.goods_price = num(a.goods_price); f.income_total = num(a.income_total);
  f.credit_to_income = ratio(f.credit_amount, f.income_total);
  f.annuity_to_income = ratio(f.annuity, f.income_total);
  f.credit_term = ratio(f.credit_amount, f.annuity);
  f.goods_to_credit = ratio(f.goods_price, f.credit_amount);
  const fam = num(a.family_members);
  f.income_per_person = ratio(f.income_total, fam);
  f.age_years = num(a.age_years);
  f.years_employed = num(a.years_employed);
  f.not_employed = Number.isNaN(f.years_employed) ? 1 : 0;
  f.employed_share_of_life = ratio(f.years_employed, f.age_years);
  f.car_age_years = num(a.car_age_years);
  f.owns_car = a.owns_car ? 1 : 0;
  f.owns_realty = a.owns_realty ? 1 : 0;
  f.children = num(a.children);
  f.family_members = fam;
  for (const c of ["region_population_relative", "region_rating", "years_since_id_change",
    "years_since_registration_change", "days_since_phone_change", "bureau_enquiries_last_year"]) {
    f[c] = num(a[c]);
  }
  for (const [c, values] of Object.entries(model.categories)) {
    const i = values.indexOf(a[c]);
    f[c] = i >= 0 ? i : NaN;
  }
  return model.features.map((name) => f[name]);
}

function next(t, i, x) {
  let v = x[t.f[i]];
  const thr = t.t[i];
  if (Array.isArray(thr)) {
    if (Number.isNaN(v) || Math.trunc(v) < 0) return t.r[i];
    return thr.includes(Math.trunc(v)) ? t.l[i] : t.r[i];
  }
  const mt = t.m[i];
  if (Number.isNaN(v) && mt !== 2) v = 0;
  if ((mt === 1 && v >= -K_ZERO && v <= K_ZERO) || (mt === 2 && Number.isNaN(v))) {
    return t.d[i] ? t.l[i] : t.r[i];
  }
  return v <= thr ? t.l[i] : t.r[i];
}

export function predictRaw(model, x) {
  let s = 0;
  for (const t of model.trees) {
    let i = 0;
    while (t.f[i] !== -1) i = next(t, i, x);
    s += t.v[i];
  }
  return s;
}

function expectedValue(t) {
  if (t.f[0] === -1) return t.v[0];
  let s = 0;
  for (let i = 0; i < t.f.length; i++) if (t.f[i] === -1) s += (t.c[i] / t.c[0]) * t.v[i];
  return s;
}

// Exact TreeSHAP (Lundberg et al. 2018, Algorithm 2); path entries are [feature, zero, one, weight].
export function treeShap(model, x) {
  const nF = model.features.length;
  const phi = new Float64Array(nF + 1);
  const extend = (m, pz, po, pi) => {
    m = m.map((e) => e.slice());
    const L = m.length;
    m.push([pi, pz, po, L === 0 ? 1 : 0]);
    for (let i = L - 1; i >= 0; i--) {
      m[i + 1][3] += (po * m[i][3] * (i + 1)) / (L + 1);
      m[i][3] = (pz * m[i][3] * (L - i)) / (L + 1);
    }
    return m;
  };
  const unwind = (m, i) => {
    m = m.map((e) => e.slice());
    const L = m.length - 1;
    let n = m[L][3];
    const z = m[i][1], o = m[i][2];
    for (let j = L - 1; j >= 0; j--) {
      if (o !== 0) {
        const t = m[j][3];
        m[j][3] = (n * (L + 1)) / ((j + 1) * o);
        n = t - (m[j][3] * z * (L - j)) / (L + 1);
      } else {
        m[j][3] = (m[j][3] * (L + 1)) / (z * (L - j));
      }
    }
    for (let j = i; j < L; j++) { m[j][0] = m[j + 1][0]; m[j][1] = m[j + 1][1]; m[j][2] = m[j + 1][2]; }
    return m.slice(0, L);
  };
  const unwoundSum = (m, i) => {
    const L = m.length - 1;
    const z = m[i][1], o = m[i][2];
    let total = 0, n = m[L][3];
    for (let j = L - 1; j >= 0; j--) {
      if (o !== 0) {
        const w = (n * (L + 1)) / ((j + 1) * o);
        total += w;
        n = m[j][3] - (w * z * (L - j)) / (L + 1);
      } else {
        total += (m[j][3] * (L + 1)) / (z * (L - j));
      }
    }
    return total;
  };
  const recurse = (t, j, m, pz, po, pi) => {
    m = extend(m, pz, po, pi);
    if (t.f[j] === -1) {
      for (let i = 1; i < m.length; i++) phi[m[i][0]] += unwoundSum(m, i) * (m[i][2] - m[i][1]) * t.v[j];
      return;
    }
    const hot = next(t, j, x);
    const cold = hot === t.l[j] ? t.r[j] : t.l[j];
    const d = t.f[j];
    let iz = 1, io = 1;
    for (let k = 1; k < m.length; k++) {
      if (m[k][0] === d) { iz = m[k][1]; io = m[k][2]; m = unwind(m, k); break; }
    }
    recurse(t, hot, m, (iz * t.c[hot]) / t.c[j], io, d);
    recurse(t, cold, m, (iz * t.c[cold]) / t.c[j], 0, d);
  };
  for (const t of model.trees) {
    phi[nF] += expectedValue(t);
    if (t.f[0] !== -1) recurse(t, 0, [], 1, 1, -1);
  }
  return phi;
}

export function riskBand(p) {
  for (const [cut, band] of [[0.03, "A"], [0.05, "B"], [0.08, "C"], [0.12, "D"], [0.2, "E"]]) {
    if (p < cut) return band;
  }
  return "F";
}

export function policyScore(pol, p) {
  const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  return Math.round(pol.offset + pol.factor * Math.log((1 - q) / q));
}

export function decide(pol, p) {
  if (p >= pol.decline_pd) return "decline";
  if (p >= pol.refer_pd) return "refer";
  return "approve";
}

// Same response body as POST /v1/score?explain=true
export function score(model, applicant, explain = true) {
  const x = buildFeatures(model, applicant);
  const raw = predictRaw(model, x);
  const p = 1 / (1 + Math.exp(-raw));
  const out = {
    model_version: model.version,
    probability_of_default: Math.round(p * 1e6) / 1e6,
    score: policyScore(model.policy, p),
    decision: decide(model.policy, p),
    risk_band: riskBand(p),
  };
  if (explain) {
    const phi = treeShap(model, x);
    const idx = model.features.map((_, i) => i).sort((a, b) => Math.abs(phi[b]) - Math.abs(phi[a]));
    out.reasons = [];
    for (const j of idx) {
      if (Math.abs(phi[j]) < 1e-4) continue;
      const name = model.features[j];
      out.reasons.push({
        feature: name, label: model.labels[name], fields: model.sources[name],
        effect: phi[j] > 0 ? "raises risk" : "lowers risk",
        log_odds: Math.round(phi[j] * 1e4) / 1e4,
      });
      if (out.reasons.length === 4) break;
    }
    out._phi = phi;
    out._x = x;
  }
  out._raw = raw;
  out._p = p;
  return out;
}

// ---- drift: Population Stability Index over the training reference bins ----
export function binCounts(spec, values) {
  if (spec.type === "numeric") {
    const counts = new Array(spec.edges.length + 2).fill(0);
    for (const raw of values) {
      const v = raw === null || raw === undefined ? NaN : Number(raw);
      if (Number.isNaN(v)) { counts[counts.length - 1]++; continue; }
      let k = 0;
      while (k < spec.edges.length && spec.edges[k] < v) k++;
      counts[k]++;
    }
    return counts;
  }
  const counts = new Array(spec.categories.length + 1).fill(0);
  for (const v of values) {
    const k = spec.categories.indexOf(v);
    counts[k >= 0 ? k : spec.categories.length]++;
  }
  return counts;
}

export function psi(expected, counts) {
  const EPS = 1e-4;
  const total = counts.reduce((s, c) => s + c, 0) || 1;
  let e = expected.map((x) => Math.max(x, EPS));
  let a = counts.map((c) => Math.max(c / total, EPS));
  const se = e.reduce((s, x) => s + x, 0), sa = a.reduce((s, x) => s + x, 0);
  e = e.map((x) => x / se); a = a.map((x) => x / sa);
  let s = 0;
  for (let i = 0; i < e.length; i++) s += (a[i] - e[i]) * Math.log(a[i] / e[i]);
  return s;
}
