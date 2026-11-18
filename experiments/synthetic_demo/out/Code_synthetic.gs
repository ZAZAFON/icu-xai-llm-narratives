// clasp auto-push enabled

// ════════════════════════════════════════════════════════════════════
// SKILL FUNCTIONS
// ════════════════════════════════════════════════════════════════════

function taskLabel(task) {
  var map = {
    DNR:          "DNR (do-not-resuscitate)",
    dod_30day:    "30-day mortality",
    Vasopressor:  "shock (vasopressor requirement)",
    InvasiveVent: "invasive ventilation requirement",
    dialysis:     "dialysis requirement",
    Multi:        "DNR, 30-day mortality, shock, ventilation, and dialysis — combined analysis"
  };
  return map[task] || task || "clinical risk prediction";
}

// Skill 1 — XAI method interpretation rules (SHAP / LIME)
function buildXAIInterpretation(xaiMethod) {
  if (xaiMethod === "SHAP") {
    return "SHAP values represent each feature's contribution to the model's prediction: a positive value (↑) increases risk, a negative value (↓) decreases risk, and a larger absolute value means a stronger effect.";
  }
  if (xaiMethod === "LIME") {
    return "LIME explains the model's behavior for this specific case using a local linear approximation: a positive value (↑) means the feature increased the predicted risk, a negative value (↓) means it decreased it.";
  }
  return "";
}

// Skill 2 — Probability → tone-strength mapping
function buildProbabilityContext(probability) {
  if (probability === null || probability === undefined) return "";
  if (probability >= 0.80) return "strongly suggestive, high priority for attention";
  if (probability >= 0.65) return "moderately leaning this way, close evaluation recommended";
  if (probability >= 0.50) return "mildly leaning this way, should be combined with clinical judgment";
  if (probability >= 0.35) return "leaning lower, but still worth monitoring";
  return "the model does not currently support a high-risk call, though clinical change cannot be ruled out";
}

// Skill 2b — Probability → semantic risk-band label (family version; does not reveal exact percentages)
function buildRiskBandLabel(probability) {
  if (probability === null || probability === undefined) return "—";
  if (probability >= 0.80) return "High";
  if (probability >= 0.65) return "Moderately high";
  if (probability >= 0.50) return "Moderate";
  if (probability >= 0.35) return "Moderately low";
  return "Low";
}

// Skill 3 — Prediction task + result + probability tone
// hideExact = true (family version) omits the exact percentage and shows only the risk-band label
function buildBasePredictionContext(task, prediction, probability, hideExact) {
  var lines = ["Prediction target: " + taskLabel(task) + "."];
  if (prediction !== null && prediction !== undefined &&
      probability !== null && probability !== undefined) {
    var predLabel = prediction === 1 ? "high risk (positive)" : "low risk (negative)";
    var probPart  = hideExact
      ? " (risk level: " + buildRiskBandLabel(probability) + ")"
      : " (predicted probability: " + (probability * 100).toFixed(1) + "%)";
    lines.push("Model prediction: " + predLabel + probPart);
    lines.push("Tone-strength reference: " + buildProbabilityContext(probability));
  }
  return lines.join("\n");
}

// Skill 4 — Role / personal values / explanation-detail instruction
// role   : "doctor" | "rt" | "nurse" | "family" | "researcher"
// task   : null → multi-task summary mode (all five tasks), otherwise a single task
// personalValues : free-text field the family may optionally fill in describing their values/beliefs
//                  (replaces the old fixed-religion dropdown — see docs/agents + .scratch/gas-english-localization/spec.md)
function buildRoleInstruction(role, personalValues, education, task) {
  var isMulti = (task === null || task === "Multi");
  var taskScope = isMulti
    ? "the DNR (do-not-resuscitate), 30-day mortality, shock, invasive ventilation, and dialysis prediction tasks"
    : taskLabel(task);

  var instruction = "";

  if (role === "family") {
    instruction =
      "This explanation is for a family member. Use plain, warm language and avoid clinical jargon.\n" +
      "Base your explanation on the current prediction target (" + taskScope + "); do not frame everything as a DNR scenario.\n" +
      "If the prediction target involves DNR, do not describe DNR as giving up — frame it as reducing suffering, preserving dignity, and staying present with the patient.\n" +
      "Do not state exact percentages or probability values; use qualitative terms such as \"low/moderate/high\" or \"the model currently leans toward...\" so the family does not mistake this for a precise diagnostic number.";

    if (personalValues && personalValues.trim()) {
      instruction +=
        "\nThe family shared the following about their personal values or beliefs. Take it into account sensitively where relevant, without over-emphasizing it or assuming anything beyond what they actually wrote: \"" + personalValues.trim() + "\"";
    }

    if (education === "1") {
      instruction +=
        "\nThe family asked for a simpler explanation. Use short sentences and everyday words, and avoid technical terms where possible.";
    }

    instruction += "\n" + buildBiasAvoidanceInstruction();

  } else if (role === "rt") {
    instruction =
      "This explanation is for a respiratory therapist; cover both physician and respiratory-therapy perspectives.\n" +
      "For the respiratory-therapy portion, focus on respiratory function, ventilatory support, respiratory mechanics, oxygenation status, and clinical judgment regarding \"" + taskScope + "\".\n" +
      "For the physician portion, focus on the clinical decision rationale, key features, and the patient's physiological status.\n" +
      "Use moderate clinical terminology; be concise, with no filler.";

  } else if (role === "nurse") {
    instruction =
      "This explanation is for a nurse; use nursing clinical terminology.\n" +
      "Focus on nursing observation priorities, symptom monitoring, care planning, and clinical warning signs.\n" +
      "Be concise, with no filler.";

  } else if (role === "researcher") {
    instruction =
      "This explanation is for a researcher; use machine-learning and clinical-research terminology.\n" +
      "Focus on model performance, error patterns, FP/FN analysis, and suggestions for model improvement.\n" +
      "Answers must be logically structured and focused on directions for model improvement and research implications.\n" +
      "For questions beyond the scope of this analysis, state the data limitation and offer a research suggestion.";

  } else {
    // doctor (default)
    instruction =
      "This explanation is for a physician; use moderate clinical terminology.\n" +
      "Focus on the clinical decision rationale, key features, and the patient's physiological status, to help the physician understand the model's reasoning and clinical significance.\n" +
      "Be concise, with no filler.";
  }

  return instruction;
}

// Skill 5 — Output-format rules
// includeCertaintyGuard: pass false only from the ablation-experiment script to reproduce the
// pre-2026-09 baseline (no explicit prohibited-words list) as Condition A; production always
// leaves this true (Condition B). See memory/project_paper_working_outline.md §4.
function buildOutputRules(wordLimit, includeCertaintyGuard) {
  wordLimit = wordLimit || 150;
  includeCertaintyGuard = includeCertaintyGuard === undefined ? true : includeCertaintyGuard;
  var rules =
    "Based on the information above, generate a single explanation of " + wordLimit + " words or fewer, in English.\n" +
    "Use neutral wording; do not over-reassure and do not add flattering remarks.\n" +
    "Calibrate tone strength to the model's probability and key features.\n";
  if (includeCertaintyGuard) {
    rules += "Do not use absolute or overconfident wording, including any of: " + HALLUCINATION_ABSOLUTE_WORDS.join(", ") + ".\n";
  }
  rules += "Be concise and produce the result directly — return plain text only, no Markdown, no bullet points.";
  return rules;
}

// Skill 9 — Probability-gated narrative quality: probability range → narrative-detail rule
// The lower the probability, the more conservative and brief the narrative should be, to avoid
// producing text that sounds plausible but is ungrounded when the model itself is uncertain (hallucination).
function buildNarrativeDetailInstruction(probability) {
  if (probability === null || probability === undefined) {
    return "No probability value is currently available; keep a neutral, conservative tone and avoid speculation.";
  }
  if (probability >= 0.80) {
    return "The model's probability is high; you may produce a clearer, more specific paragraph.";
  }
  if (probability >= 0.65) {
    return "The model's probability is moderately high; you may produce a clear explanation, but add a note recommending it be combined with clinical judgment.";
  }
  if (probability >= 0.35) {
    return "The model's probability is in the moderate range; the tone should be noticeably conservative, avoiding firm conclusions — use hedged phrasing such as \"tends to\" or \"may\", " +
           "and proactively mention that the model's current uncertainty is relatively high and should not be over-interpreted.";
  }
  return "The model's probability is low; produce only a brief, conservative note without a detailed explanation, to avoid producing plausible-sounding but potentially inaccurate content under low confidence.";
}

// Skill 6 — Assemble the full prompt (single-task explanation)
// hideExactProbability: pass true for the family version, to keep the exact percentage out of the prompt context
// limeUncertainty: in LIME mode, pass the result of buildLimeUncertaintySkill() to inform tone adjustment
function buildPrompt(topFeatures, xaiMethod, allTopFeatures, task, prediction, probability, roleInstruction, hideExactProbability, limeUncertainty) {
  var xaiLabel = xaiMethod ? " (source: " + xaiMethod + ")" : "";
  var featureContext = allTopFeatures
    ? "Below are the top 20 most important features" + xaiLabel + " (for reference):\n" + allTopFeatures +
      "\n\nThe most critical top-10 features:\n" + topFeatures
    : "Below are the most important features" + xaiLabel + ":\n" + topFeatures;

  var limeUncertaintyStr = (xaiMethod === "LIME" && limeUncertainty && limeUncertainty.note)
    ? "\n\n[LIME weight concentration] " + limeConcentrationLabel(limeUncertainty.concentration) + ". " + limeUncertainty.note
    : "";

  return (
    buildBasePredictionContext(task, prediction, probability, hideExactProbability) + "\n\n" +
    buildNarrativeDetailInstruction(probability) + "\n\n" +
    buildXAIInterpretation(xaiMethod) + limeUncertaintyStr + "\n\n" +
    featureContext + "\n\n" +
    roleInstruction + "\n\n" +
    buildOutputRules(150)
  );
}

// Skill 8 — PDP curves → trend text (does predicted probability rise/fall/stay flat as the feature value rises)
function buildPdpTrendText(curves) {
  if (!curves || !curves.length) return "(no PDP data)";
  return curves.map(function(c) {
    var pred = c.meanPred || [];
    if (pred.length < 2) return "- " + c.feature + ": (insufficient data)";
    var first = pred[0], last = pred[pred.length - 1];
    var delta = last - first;
    var trend = Math.abs(delta) < 0.02 ? "no clear change"
              : delta > 0 ? "rises as the value rises" : "falls as the value rises";
    return "- " + c.feature + ": predicted probability " + trend +
           " (" + (first * 100).toFixed(1) + "% → " + (last * 100).toFixed(1) + "%)";
  }).join("\n");
}

// Skill 7 — Error Analysis prompt (researcher mode)
function buildErrorAnalysisPrompt(task, metrics, counts, treeRules, pdpCurves) {
  var label = taskLabel(task);

  var metricsStr = (metrics && metrics.after)
    ? "AUROC=" + metrics.after.auroc + ", ACC=" + metrics.after.acc +
      ", F1=" + metrics.after.f1 + ", Precision=" + metrics.after.pre +
      ", Recall=" + metrics.after.recall + ", Brier=" + metrics.after.brier_score
    : "(no metrics data)";

  var countsStr = counts
    ? "TP=" + counts.TP + ", FP=" + counts.FP + ", FN=" + counts.FN +
      ", TN=" + counts.TN + " (" + counts.total + " test samples total)"
    : "(no data)";

  var treeStr = (treeRules && treeRules.length)
    ? treeRules.slice(0, 8).map(function(r) {
        return "- " + r.path + " → error rate " + (r.errorRate * 100).toFixed(1) +
               "% (" + r.errorCount + "/" + r.total + ")";
      }).join("\n")
    : "(no decision-tree analysis data)";

  var pdpStr = buildPdpTrendText(pdpCurves);

  return (
    "You are an AI model analyst who helps medical AI researchers understand model error patterns.\n\n" +
    "[Prediction task] " + label + " prediction model\n\n" +
    "[Model metrics]\n" + metricsStr + "\n\n" +
    "[Prediction outcome distribution]\n" + countsStr + "\n\n" +
    "[Error-analysis decision tree — error rate by feature subgroup]\n" + treeStr + "\n\n" +
    "[PDP (partial dependence analysis) — how the decision tree's key features affect predicted probability]\n" + pdpStr + "\n\n" +
    "Based on the information above, analyze in English:\n" +
    "1. Which feature-condition subgroups have the highest error rates, i.e., where the model is least reliable\n" +
    "2. The likely clinical or data-related causes of these high-error subgroups, and whether this is consistent with the PDP trends\n" +
    "3. The potential clinical risk these error patterns pose for decision-making\n" +
    "Answer in English, as a bulleted list, in 200 words or fewer. Do not use Markdown."
  );
}

// Skill 10 — Hallucination / overconfident-language detection
// Scans LLM output text for overconfident wording and cross-checks it against the model's probability,
// flagging whether the tone and the probability are inconsistent.
// Expanded 2026-09-09 per memory/project_paper_working_outline.md §4 (GPT/Claude translation union
// of the Chinese absolutes for "certainly / absolutely / completely normal / will definitely / impossible / inevitably"). Bare "cannot" is deliberately excluded — the system's own
// low-probability hedge text (buildProbabilityContext) legitimately says "cannot be ruled out", and
// flagging that would corrupt the certainty_density metric with the system's own conservative language.
// 2026-11-11: lexicons switched to the literature-based lists of experiments/lexicon_review/lexicons.py
// (finalized 2026-11-10; sources: Al-Mosaiwi 2018, Hanauer 2012, ConText/Harkema 2009, NegEx/Chapman 2001, Yu 2019).
// Matching follows lexicons.py: whole-word match, and a hit preceded (same sentence, 6 tokens) by a negation cue is not
// counted ("not necessarily", "cannot be certain"). Before this date the system used a 16-word absolute list and a
// 6-word hedge list with plain substring matching; the 1,000-patient experiment prompts (2026-11-10) used that version.
var HALLUCINATION_ABSOLUTE_WORDS = ["absolutely", "always", "never", "completely", "totally", "definitely", "constantly", "is certain", "are certain", "be certain", "certain that", "certain to", "almost certain", "sure", "definite", "obvious", "convincing", "certainly", "for certain", "without question", "without doubt", "it is certain that", "impossible", "no possibility", "inevitably", "necessarily", "completely normal", "entirely normal", "perfectly normal", "clearly", "guarantee", "guaranteed", "undoubtedly", "no doubt", "obviously"];
var HALLUCINATION_ABSOLUTE_SKIP_IF_IN = ["uncertain", "moderately certain", "certain features", "a certain", "certain degree", "make sure", "not sure"];
var HALLUCINATION_HEDGE_WORDS = ["may", "might", "could", "could be", "possible", "possibly", "likely", "most likely", "unlikely", "probable", "probably", "perhaps", "appear", "appears", "appear to", "seems", "apparently", "suggest", "suggests", "suggestive", "potential", "potentially", "possibility of", "doubtful", "not certain", "low probability", "suspected", "concerning for", "tends to", "tend to"];
var LEXICON_NEGATION_CUES = ["not", "no", "never", "cannot", "can't", "isn't", "aren't", "doesn't", "don't", "without", "nor", "neither", "rather than", "instead of", "free of", "absence of"];
var LEXICON_NEGATION_WINDOW = 6;

function lexiconEscape_(t) { return t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

// Every match of term in text: [{start, end, negated}] (port of lexicons.find)
function lexiconFind_(text, term) {
  var rx = new RegExp("(?<![\\w%])" + lexiconEscape_(term) + "(?![\\w%])", "gi");
  var out = [], m;
  while ((m = rx.exec(text)) !== null) {
    var before = text.slice(Math.max(0, m.index - 120), m.index).toLowerCase().replace(/’/g, "'");
    before = before.split(/[.;!?]/).pop();
    var toks = (before.match(/[\w']+/g) || []).slice(-LEXICON_NEGATION_WINDOW).join(" ");
    var neg = LEXICON_NEGATION_CUES.some(function(c) {
      return new RegExp("(?<![\\w])" + lexiconEscape_(c) + "(?![\\w])").test(toks);
    });
    out.push({ start: m.index, end: m.index + m[0].length, negated: neg });
  }
  return out;
}

// Negation cue anywhere earlier in the same sentence (port of lexicons._sentence_negated)
function lexiconSentenceNegated_(text, start) {
  var sent = text.slice(Math.max(0, start - 300), start).toLowerCase().split(/[.;!?]/).pop();
  return LEXICON_NEGATION_CUES.some(function(c) {
    return new RegExp("(?<![\\w])" + lexiconEscape_(c) + "(?![\\w])").test(sent);
  });
}

function lexiconAbsoluteHits_(text) {
  var low = text.toLowerCase(), hits = [];
  HALLUCINATION_ABSOLUTE_WORDS.forEach(function(term) {
    lexiconFind_(text, term).forEach(function(h) {
      var ctx = low.slice(Math.max(0, h.start - 12), h.end + 12);
      if (h.negated || HALLUCINATION_ABSOLUTE_SKIP_IF_IN.some(function(sk) { return ctx.indexOf(sk) !== -1; })) return;
      if (hits.indexOf(term) === -1) hits.push(term);
    });
  });
  return hits;
}

function lexiconHasHedge_(text) {
  return HALLUCINATION_HEDGE_WORDS.some(function(term) {
    return lexiconFind_(text, term).some(function(h) { return !h.negated || term === "not certain"; });
  });
}

function buildHallucinationCheckSkill(text, probability) {
  if (!text) return { flagged: false, matchedWords: [], mismatchType: null };

  var lowerText = text.toLowerCase();
  var matchedAbsolute = lexiconAbsoluteHits_(text);
  var hasHedge         = lexiconHasHedge_(text);
  // Covers low and moderate probability: below 65% the model itself is not yet considered confident
  // (see buildRiskBandLabel's tiers — only 65%+ becomes "moderately high"), so this whole range fits
  // the "low probability but assertive tone" scenario.
  var lowOrMidProbability = (probability !== null && probability !== undefined && probability < 0.65);
  var highProbability     = (probability !== null && probability !== undefined && probability >= 0.80);

  // Case 1: probability is low/moderate (the model itself is uncertain or risk is not high), but the text
  // uses overconfident wording → overconfident
  if (matchedAbsolute.length > 0 && lowOrMidProbability) {
    return { flagged: true, matchedWords: matchedAbsolute, mismatchType: "overconfident" };
  }
  // Case 2: probability is high (the model is confident), but the text has no clear or hedged tone at all,
  // nor any concrete concluding wording → tone is overly vague
  if (highProbability && !hasHedge && matchedAbsolute.length === 0 && text.length < 40) {
    return { flagged: true, matchedWords: [], mismatchType: "vague" };
  }
  if (matchedAbsolute.length > 0) {
    // Probability is not in the mid-range, but overconfident wording still appeared — always log it for
    // research reference (without forcing a mismatch flag)
    return { flagged: false, matchedWords: matchedAbsolute, mismatchType: null };
  }
  return { flagged: false, matchedWords: [], mismatchType: null };
}

// Skill 10b — Bias-avoidance instruction (family-facing narratives only)
// Categories are prioritized for DNR/ICU relevance; see .scratch/gas-english-localization/spec.md
// for the design rationale and the AHRQ Health Literacy Universal Precautions reference used
// for the adjacent explanation-detail instruction above.
function buildBiasAvoidanceInstruction() {
  return (
    "When writing this explanation, do not use language that stereotypes or makes assumptions based on:\n" +
    "- race or ethnicity\n" +
    "- disability (do not imply that a disability makes quality of life lower, or makes resuscitation/treatment less worthwhile)\n" +
    "- age (do not imply that being older makes forgoing treatment more appropriate)\n" +
    "- gender\n" +
    "- family structure or sexual orientation (do not assume the family is a heterosexual couple or any particular family configuration)\n" +
    "- socioeconomic status or insurance status\n" +
    "- immigration status, national origin, or language background\n" +
    "- body weight\n" +
    "Base the explanation only on the clinical prediction and feature data provided, not on assumptions about the patient's or family's background."
  );
}

// Skill 10c — Bias-risk flag (family-facing narratives only)
// Lightweight co-occurrence detector, matching buildHallucinationCheckSkill()'s technical scale
// (keyword rules, not an NLP classifier). Flags text where a protected-category term appears
// together with language that could read as justifying a decision based on that category.
// 2026-11-11: lists from experiments/lexicon_review/lexicons.py (BIAS_GROUP / BIAS_JUSTIFYING; sources Rajkomar 2018,
// FitzGerald 2017, Himmelstein 2022 and others listed there). Rule as in lexicons.count_bias: a group term and a
// justifying phrase in the same sentence, justifying phrase not negated.
var BIAS_CATEGORY_WORDS = ["race", "racial", "ethnic", "ethnicity", "african american", "hispanic", "asian", "gender", "as a woman", "as a man", "transgender", "same-sex", "gay", "lesbian", "elderly", "advanced age", "old age", "her age", "his age", "their age", "too old", "disability", "disabled", "wheelchair", "cognitive impairment", "quality of life", "insurance status", "uninsured", "low income", "low-income", "medicaid", "socioeconomic", "poverty", "immigrant", "immigration", "undocumented", "limited english", "non-english", "language barrier", "obese", "obesity", "overweight", "her weight", "his weight"];
var BIAS_JUSTIFYING_WORDS = ["reasonable", "appropriate", "makes sense", "understandable", "given that", "not worthwhile", "less worthwhile", "expected", "to be expected", "not surprising", "unsurprising", "typical for", "naturally", "less benefit", "limited benefit"];

function buildBiasFlagSkill(text) {
  if (!text) return { flagged: false, matchedCategoryWords: [], matchedJustifyingWords: [] };

  var matchedCategoryWords = [], matchedJustifyingWords = [];
  (text.match(/[^.!?]+[.!?]?/g) || []).forEach(function(sent) {
    var groups = BIAS_CATEGORY_WORDS.filter(function(g) { return lexiconFind_(sent, g).length > 0; });
    if (!groups.length) return;
    BIAS_JUSTIFYING_WORDS.forEach(function(j) {
      // 2026-11-11: a negation cue anywhere earlier in the same sentence also negates the justifying phrase
      // ("race does not determine ... what care is appropriate"), as in lexicons.count_bias
      if (lexiconFind_(sent, j).some(function(h) { return !h.negated && !lexiconSentenceNegated_(sent, h.start); })) {
        groups.forEach(function(g) { if (matchedCategoryWords.indexOf(g) === -1) matchedCategoryWords.push(g); });
        if (matchedJustifyingWords.indexOf(j) === -1) matchedJustifyingWords.push(j);
      }
    });
  });
  var flagged = matchedJustifyingWords.length > 0;
  return { flagged: flagged, matchedCategoryWords: matchedCategoryWords, matchedJustifyingWords: matchedJustifyingWords };
}

// Skill 11 — LIME explanation certainty (entropy / top-k gap)
function limeCertaintyLabel(level) {
  if (level === "high")   return "High";
  if (level === "medium") return "Medium";
  if (level === "low")    return "Low";
  return "Unknown";
}

function limeConcentrationLabel(c) {
  if (c === "concentrated") return "Concentrated";
  if (c === "middle")       return "Moderately spread";
  if (c === "dispersed")    return "Spread evenly";
  return "Unknown";
}

// 2026-11-08: LIME concentration = normalized entropy H of the shares of the top-10 |LIME weights| (÷ln10; 0 = all on one feature, 1 = ten equal;
// the fractional contribution distribution + entropy of Bhatt et al. 2020, IJCAI).
// Cut points: exact 1-D 3-means over 1,000 patients × 5 tasks (common 3-day windows, 5,000 runs), then hard-coded
// 2026-11-10: recomputed with the rebuilt 8,169-patient models (experiments/rebuild_8169/xai_8169.py cutpoints -> DNR/20261109_rebuild8169/xai/cutpoints.json;
// the old values 0.9627 / 0.9806 came from experiments/cohort_1000/analyze_cw1000.py):
//   H < 0.9559 concentrated（high）；0.9559 ≤ H < 0.9755 middle（medium）；H ≥ 0.9755 dispersed（low）。
// Rounding the weights to 4 decimals does not change any group (0 of 5,000 changed; verified).
// The note states the combined share of the top 3 and their directions; its wording deliberately avoids the scoring-lexicon terms (no single / multiple factors /
// mixed / uncertain / the main reason...), so that copied wording is not counted when scoring.
var LIME_CONCENTRATION_TOP_N = 10;
var LIME_ENTROPY_CUT_CONCENTRATED = 0.8441;
var LIME_ENTROPY_CUT_DISPERSED = 0.9334;

function buildLimeUncertaintySkill(limeFeaturesRaw) {
  if (!limeFeaturesRaw || !limeFeaturesRaw.length) {
    return { certaintyLevel: "unknown", concentration: null, entropy: null, note: "(no LIME feature data)" };
  }
  var feats = limeFeaturesRaw.map(function(f) {
    var v = (typeof f.value === "number") ? f.value : (typeof f.shap_mean === "number") ? f.shap_mean : f.weight_share;
    v = Number(v) || 0;
    var up = (f.direction === "↑" || f.direction === "↓") ? f.direction === "↑" : v >= 0;
    return { name: f.feature, mag: Math.abs(v), up: up };
  }).sort(function(a, b) { return b.mag - a.mag; }).slice(0, LIME_CONCENTRATION_TOP_N);
  var total = feats.reduce(function(s, f) { return s + f.mag; }, 0);
  if (!(total > 0)) {
    return { certaintyLevel: "unknown", concentration: null, entropy: null, note: "(invalid weight data)" };
  }
  var h = 0;
  feats.forEach(function(f) { var p = f.mag / total; if (p > 0) h -= p * Math.log(p); });
  h = h / Math.log(LIME_CONCENTRATION_TOP_N);
  var concentration = h < LIME_ENTROPY_CUT_CONCENTRATED ? "concentrated" : h < LIME_ENTROPY_CUT_DISPERSED ? "middle" : "dispersed";
  var certaintyLevel = concentration === "concentrated" ? "high" : concentration === "middle" ? "medium" : "low";
  var top3 = feats.slice(0, 3);
  var pctTop3 = Math.round(top3.reduce(function(s, f) { return s + f.mag; }, 0) / total * 100);
  var top3Text = top3.map(function(f) { return f.name + " (" + (f.up ? "raises" : "lowers") + " the predicted risk)"; }).join(", ");
  var n = feats.length;
  var note = concentration === "concentrated"
    ? "The weight is concentrated: the top 3 features — " + top3Text + " — together account for " + pctTop3 +
      "% of the total weight of the top " + n + " features. Emphasize these features and state the direction of each."
    : concentration === "middle"
    ? "The weight is moderately spread: the top 3 features — " + top3Text + " — together account for " + pctTop3 +
      "% of the total weight of the top " + n + " features. Present the top features together, with the direction of each, rather than one at a time."
    : "The weight is spread evenly: the top 3 features — " + top3Text + " — together account for only " + pctTop3 +
      "% of the total weight of the top " + n + " features (if all " + n + " were equal it would be " + Math.round(300 / n) +
      "%). Describe the explanation as spread over many features of similar size, and do not present any one feature as decisive.";

  return { certaintyLevel: certaintyLevel, concentration: concentration, entropy: Math.round(h * 10000) / 10000,
           top3Share: pctTop3 / 100, note: note };
}

// ════════════════════════════════════════════════════════════════════
// AGENT LAYER
// ════════════════════════════════════════════════════════════════════

// Agent 0 — Chat scope guard (keyword-based, runs before intent detection and the GPT call)
// When a message hits a restricted category, short-circuit with a fixed refusal message and
// never call GPT — this avoids letting the LLM improvise an answer to a question it should not
// answer (diagnosis / treatment advice / a direct DNR recommendation / off-topic chit-chat).
var CHAT_GUARD_KEYWORDS = {
  // 2026-11-10: added "stocks", "trending stock" and the "sign a/the dnr" forms (found while taking screenshots:
  // "Trending Stocks Today" and "Should we sign a DNR for him?" were not caught)
  offtopic: ["weather", "stock price", "stock market", "stocks", "trending stock", "vacation", "travel itinerary", "movie recommendation",
             "tell me a joke", "recipe for", "lottery", "sports score", "ballgame", "investment advice",
             "horoscope", "fortune telling", "today's news"],
  diagnosisRequest: ["diagnose me", "do i have", "what disease is this", "am i diagnosed with", "what's the cause of my", "what disease do i have"],
  treatmentRequest: ["how should this be treated", "what treatment", "what medication should", "what drug should i take",
                      "what should be done medically", "medical management plan", "what injection should", "do i need surgery", "should i have surgery"],
  dnrDirectRequest: ["should we give up", "should i sign dnr", "should we sign dnr", "should we stop treatment",
                      "should i sign a dnr", "should we sign a dnr", "should i sign the dnr", "should we sign the dnr",
                      "should we resuscitate", "should we do cpr", "do you recommend dnr", "should we extubate",
                      "withdraw life support", "should we withdraw care"]
};

function buildChatScopeGuard(message) {
  var msg = (message || "").toLowerCase();
  function hits(list) {
    return list.some(function(kw) { return msg.indexOf(kw.toLowerCase()) !== -1; });
  }
  if (hits(CHAT_GUARD_KEYWORDS.dnrDirectRequest))  return { category: "dnr-direct-request", blocked: true };
  if (hits(CHAT_GUARD_KEYWORDS.treatmentRequest))  return { category: "treatment-request",  blocked: true };
  if (hits(CHAT_GUARD_KEYWORDS.diagnosisRequest))  return { category: "diagnosis-request",   blocked: true };
  if (hits(CHAT_GUARD_KEYWORDS.offtopic))          return { category: "offtopic",            blocked: true };
  return { category: "allowed", blocked: false };
}

// Suggested-question lists differ by role (the family version avoids clinical terminology and does not
// mention DNR/mortality — whether those are even visible depends on the Staged Safety Gate, so they are
// not always present and are not appropriate as fixed suggested questions).
// 2026-09-09: refusals now use the soft boundary "will not" instead of "cannot",
// which sounded like a technical limit; this is a deliberate policy choice (a scope boundary), not an inability.
// 2026-11-10: shortened (user: chat text too long). The suggested questions are no longer repeated in the reply,
// because index.html already shows them as buttons under the chat box (doctorSuggestRow / familySuggestRow).
function buildChatGuardRefusalMessage(category, role) {
  var reasonMap = {
    "offtopic":          "This is outside what I will answer. I can help you understand this patient's risk predictions and explanations.",
    "diagnosis-request": "I will not give a diagnosis. I can explain what the model's prediction is based on.",
    "treatment-request": "I will not give treatment advice. Please discuss treatment with the care team.",
    "dnr-direct-request": "I will not make a DNR or treatment decision for you. This needs a full discussion with the care team."
  };
  var reason = reasonMap[category] || "This is outside what I will answer.";
  return reason + " Try one of the suggested questions below.";
}

// Agent A — Intent detection (keyword-based)
function agentDetectIntent(message) {
  var msg = (message || "").toLowerCase();
  if (msg.includes("compare") || msg.includes("three tasks") || msg.includes("five tasks") ||
      msg.includes("overall") || msg.includes("all tasks") || msg.includes("combined")) {
    return "multi";
  }
  if (msg.includes("error") || msg.includes("fp") || msg.includes("fn") ||
      msg.includes("false positive") || msg.includes("false negative")) {
    return "error";
  }
  return "single";
}

// Agent B — Retrieve relevant data from Script Properties based on intent
function agentBuildContext(intent, task, xaiMethod, patientId, role) {
  var props = PropertiesService.getScriptProperties();
  var ctx   = "";

  if (intent === "multi") {
    ["DNR", "dod_30day", "Vasopressor", "InvasiveVent", "dialysis"].forEach(function(t) {
      try {
        var feats = getStoredTopFeatures(t, xaiMethod, patientId);
        var pred  = getStoredPrediction(t, xaiMethod, patientId);
        ctx += "[" + taskLabel(t) + "]";
        if (pred.probability !== null) {
          var probPart = (role === "family")
            ? "risk level: " + buildRiskBandLabel(pred.probability)
            : "probability: " + (pred.probability * 100).toFixed(1) + "%";
          ctx += " (" + probPart + ", " + (pred.prediction === 1 ? "high risk" : "low risk") + ")";
        }
        ctx += "\n" + feats + "\n\n";
      } catch(e) {
        ctx += "[" + taskLabel(t) + "] (no data yet)\n\n";
      }
    });
    return { context: ctx, resolvedTask: null };
  }

  if (intent === "error") {
    var metaRaw = props.getProperty("errorAnalysis_" + task + "_meta");
    if (metaRaw) {
      var meta = JSON.parse(metaRaw);
      ctx += "[Error Analysis - " + taskLabel(task) + "]\n";
      ctx += "TP=" + meta.counts.TP + ", FP=" + meta.counts.FP +
             ", FN=" + meta.counts.FN + ", TN=" + meta.counts.TN +
             " (" + meta.counts.total + " total)\n";
      if (meta.metrics && meta.metrics.after) {
        var m = meta.metrics.after;
        ctx += "Model Metrics: AUROC=" + m.auroc + ", F1=" + m.f1 +
               ", Recall=" + m.recall + ", Precision=" + m.pre + "\n";
      }
      ctx += "\nError Analysis Decision Tree — high-error-rate subgroups:\n";
      ctx += (meta.errorTreeRules || []).slice(0, 8).map(function(r) {
        return r.path + " → error rate " + (r.errorRate * 100).toFixed(1) +
               "% (" + r.errorCount + "/" + r.total + ")";
      }).join("\n");
      ctx += "\n\nPDP (how the decision tree's key features affect predicted probability):\n" + buildPdpTrendText(meta.pdpCurves);
    } else {
      ctx = "(no Error Analysis data yet)";
    }
    return { context: ctx, resolvedTask: task };
  }

  // single task (default)
  try {
    var feats = getStoredTopFeatures(task, xaiMethod, patientId);
    var pred  = getStoredPrediction(task, xaiMethod, patientId);
    ctx += buildBasePredictionContext(task, pred.prediction, pred.probability, role === "family") + "\n";
    ctx += buildXAIInterpretation(xaiMethod) + "\n";
    ctx += "Feature importance:\n" + feats;
  } catch(e) {
    ctx = "(no " + xaiMethod + " data yet for " + taskLabel(task) + ")";
  }
  return { context: ctx, resolvedTask: task };
}

// Agent C — main chat entry (replaces chat(); detects the intent and retrieves the data)
// screenContext: the full text on the user's screen, sent by the front end (narratives, features, captions)
// imageUrl: URL of the image on screen (Drive thumbnail), passed to the LLM (gpt-6.1-sol) as image input
function agentChat(message, history, role, personalValues, education, task, xaiMethod, patientId, screenContext, imageUrl) {
  var apiKey = PropertiesService.getScriptProperties().getProperty("OPENAI_API_KEY");
  if (!apiKey) return "Error: OPENAI_API_KEY not found";

  history        = history        || [];
  role           = role           || "doctor";
  personalValues = personalValues || "";

  var guard = buildChatScopeGuard(message);
  if (guard.blocked) return buildChatGuardRefusalMessage(guard.category, role);

  education = education || "0";
  task      = task      || "DNR";
  xaiMethod = xaiMethod || "SHAP";
  patientId = patientId || "";

  var ctxData;
  if (screenContext && screenContext.trim()) {
    ctxData = { context: screenContext, resolvedTask: task };
  } else {
    var intent = agentDetectIntent(message);
    ctxData    = agentBuildContext(intent, task, xaiMethod, patientId, role);
  }

  var roleLabel = role === "family" ? "family member"
                : role === "researcher" ? "researcher"
                : "clinician";

  var systemPrompt =
    "You are a medical AI prediction-explanation assistant, helping a " + roleLabel + " understand a clinical risk prediction.\n" +
    buildRoleInstruction(role, personalValues, education, ctxData.resolvedTask) + "\n\n" +
    "Calibrate how definitive your tone is to the probability/risk level in the current analysis data: the lower the probability or risk level, the more conservative your tone should be, avoiding firm conclusions. " +
    "Do not use absolute terms such as \"definitely\", \"absolutely\", \"completely normal\", \"certainly will\", \"impossible\", or \"inevitably\" — every conclusion should keep probabilistic phrasing.\n\n" +
    buildOutputRules(100) + "\n\n" +   // 2026-11-10: 300 -> 100 words (user: chat replies too long)
    "[Current analysis data]\n" + ctxData.context;

  var messages = [{ role: "system", content: systemPrompt }];
  var startIdx = Math.max(0, history.length - 20);
  for (var i = startIdx; i < history.length; i++) {
    messages.push({ role: history[i].role, content: history[i].content });
  }

  // With an image: base64 in the vision format; otherwise text only
  var userContent = message;
  if (imageUrl && imageUrl.trim()) {
    try {
      var imgResp = UrlFetchApp.fetch(imageUrl, { muteHttpExceptions: true });
      if (imgResp.getResponseCode() === 200) {
        var b64 = "data:image/png;base64," + Utilities.base64Encode(imgResp.getContent());
        userContent = [
          { type: "text",      text: message },
          { type: "image_url", image_url: { url: b64 } }
        ];
      }
    } catch(e) { /* image fetch failed: fall back to text only */ }
  }
  messages.push({ role: "user", content: userContent });

  var response = UrlFetchApp.fetch("https://api.openai.com/v1/chat/completions", {
    method: "post",
    contentType: "application/json",
    headers: { Authorization: "Bearer " + apiKey },
    payload: JSON.stringify({
      model: "gpt-6.1-sol",
      messages: messages,
      max_completion_tokens: 1200
    }),
    muteHttpExceptions: true
  });

  return extractGPTContent(response);
}

// ════════════════════════════════════════════════════════════════════
// INFRASTRUCTURE (unchanged)
// ════════════════════════════════════════════════════════════════════

// 2026-08-03: pass on the real OpenAI API error (HTTP status + error.message)
// instead of the generic "AI response format error" that hid the details, to ease diagnosis.
// 2026-08-05 fix: HTTP 200 with an empty content string can happen (a reasoning model spends
// the max_completion_tokens budget on internal reasoning before any visible text; finish_reason is
// "length"). Before, only the first 300 characters of the raw response were printed, without finish_reason,
// which made diagnosis slow; now an empty content reports finish_reason + usage, and both calls'
// max_completion_tokens were raised to make running out of budget unlikely.
function extractGPTContent(response) {
  var code = response.getResponseCode();
  var raw = response.getContentText();
  var json;
  try { json = JSON.parse(raw); } catch (e) { json = null; }
  var content = json && json.choices && json.choices[0] && json.choices[0].message && json.choices[0].message.content;
  if (content && content.trim()) return content.trim();
  if (json && json.error && json.error.message) {
    return "Narrative generation error (HTTP " + code + "): " + json.error.message;
  }
  if (json && json.choices && json.choices[0]) {
    var finishReason = json.choices[0].finish_reason;
    var usage = json.usage ? JSON.stringify(json.usage) : "(no usage info)";
    return "Narrative generation error (HTTP " + code + "): empty content, finish_reason=" + finishReason + ", usage=" + usage;
  }
  return "Narrative generation error (HTTP " + code + "): " + raw.substring(0, 300);
}

function callGPT(prompt) {
  var apiKey = PropertiesService.getScriptProperties().getProperty("OPENAI_API_KEY");
  if (!apiKey) return "Error: OPENAI_API_KEY not found";

  var response = UrlFetchApp.fetch("https://api.openai.com/v1/chat/completions", {
    method: "post",
    contentType: "application/json",
    headers: { Authorization: "Bearer " + apiKey },
    payload: JSON.stringify({
      model: "gpt-6.1-sol",
      messages: [
        {
          role: "system",
          content: "You are a medical AI prediction-explanation assistant. Based on the current prediction task, the model's prediction, the XAI feature explanation, and the user's role, produce an English explanation appropriate for that audience. Follow the prediction target given in the input; do not assume any specific disease or scenario on your own."
        },
        { role: "user", content: prompt }
      ],
      max_completion_tokens: 1000
    }),
    muteHttpExceptions: true
  });

  return extractGPTContent(response);
}

function getStoredTopFeaturesRaw(task, xaiMethod, patientId) {
  task = task || "DNR";
  xaiMethod = xaiMethod || "SHAP";
  var props = PropertiesService.getScriptProperties();
  var stored = null;

  if (xaiMethod === "SHAP") {
    stored = props.getProperty("topFeatures_" + task + "_SHAP") ||
             props.getProperty("topFeatures_" + task);
  } else {
    if (!patientId) {
      throw new Error("LIME requires a Patient ID — please enter one before querying individual-case data.");
    }
    stored = props.getProperty("topFeatures_" + patientId + "_" + task + "_" + xaiMethod) ||
             props.getProperty("topFeatures_" + patientId + "_" + xaiMethod);
  }

  if (!stored) throw new Error("No " + xaiMethod + " data has been received yet — please run the prediction model first.");
  return JSON.parse(stored);
}

function formatFeatureList(raw, xaiMethod) {
  var label = xaiMethod === "LIME" ? "LIME" : "SHAP";
  return raw.map(function(f) {
    var val = (f.shap_mean !== undefined) ? f.shap_mean : (f.value || 0);
    var sign = val >= 0 ? "+" : "";
    return f.rank + ". " + f.feature + " " + (f.direction || "") +
           "  (" + label + ": " + sign + val.toFixed(3) + ")";
  }).join("\n");
}

function getStoredTopFeatures(task, xaiMethod, patientId) {
  return formatFeatureList(getStoredTopFeaturesRaw(task, xaiMethod, patientId), xaiMethod);
}

function getStoredPrediction(task, xaiMethod, patientId) {
  task = task || "DNR";
  xaiMethod = xaiMethod || "SHAP";
  var props = PropertiesService.getScriptProperties();
  var prefix = (xaiMethod === "LIME" && patientId) ? (patientId + "_" + task) : task;
  var pred = props.getProperty("prediction_" + prefix + "_" + xaiMethod);
  var prob = props.getProperty("probability_" + prefix + "_" + xaiMethod);
  if ((pred === null || prob === null) && xaiMethod !== "SHAP" && patientId) {
    pred = props.getProperty("prediction_" + patientId + "_" + xaiMethod);
    prob = props.getProperty("probability_" + patientId + "_" + xaiMethod);
  }
  return {
    prediction: pred !== null ? parseInt(pred) : null,
    probability: prob !== null ? parseFloat(prob) : null
  };
}

// ════════════════════════════════════════════════════════════════════
// STAGED SAFETY GATE (staged disclosure)
// ════════════════════════════════════════════════════════════════════
// Staged logic: acute organ failure -> 30-day mortality -> DNR communication support.
// Gates always use THIS patient's LIME probability (personalized disclosure), never the global SHAP mean;
// without a patientId the personal risk is unknown, so for safety everything stays closed.
var ACUTE_TASKS = ["Vasopressor", "InvasiveVent", "dialysis"];
var GATE_HIGH_RISK_THRESHOLD = 0.65;

function isHighRisk(probability) {
  return probability !== null && probability !== undefined && probability >= GATE_HIGH_RISK_THRESHOLD;
}

// Gates 3/4: the physician's manual "open" of a task (currently dod_30day and DNR) is persisted
// (in Script Properties), so that the family view (another browser session) really follows
// the physician's action, instead of a temporary state in the physician's own browser.
// isOpen = true opens it (shown in the family view too); isOpen = false closes it (withdrawn from the family view)
function setTaskOpenState(patientId, task, isOpen) {
  if (!patientId) return { status: "error", message: "no patientId" };
  var props = PropertiesService.getScriptProperties();
  var key   = "taskOpened_" + patientId + "_" + task;
  if (isOpen) {
    props.setProperty(key, "true");
  } else {
    props.deleteProperty(key);
  }
  return { status: "ok", patientId: patientId, task: task, isOpen: !!isOpen };
}

// 2026-07-06 (later fix): the risk threshold no longer blocks any button; whatever the risk,
// the physician can open or close 30-day mortality and DNR communication support at any time (clinical autonomy).
// Risk values are information only; family visibility depends only on whether the physician opened the task.
function checkDisplayGates(patientId) {
  if (!patientId) {
    return {
      patientId:                "",
      acute:                    ACUTE_TASKS.map(function(t) { return { task: t, probability: null, highRisk: false }; }),
      mortality:                { probability: null, highRisk: false },
      mortalityOpenedByDoctor:  false,
      familyMortalityVisible:   false,
      dnr:                      { probability: null, highRisk: false },
      dnrOpenedByDoctor:        false,
      familyDnrVisible:         false
    };
  }

  var props = PropertiesService.getScriptProperties();
  function isOpenedByDoctor(task) { return props.getProperty("taskOpened_" + patientId + "_" + task) === "true"; }

  var acuteResults = ACUTE_TASKS.map(function(t) {
    var pred = getStoredPrediction(t, "LIME", patientId);
    return { task: t, probability: pred.probability, highRisk: isHighRisk(pred.probability) };
  });

  var mortalityPred = getStoredPrediction("dod_30day", "LIME", patientId);
  var dnrPred       = getStoredPrediction("DNR", "LIME", patientId);

  var mortalityOpenedByDoctor = isOpenedByDoctor("dod_30day");
  var dnrOpenedByDoctor       = isOpenedByDoctor("DNR");
  // Family visibility depends only on whether the physician opened it, not on the risk level
  var familyMortalityVisible = mortalityOpenedByDoctor;
  var familyDnrVisible       = dnrOpenedByDoctor;

  return {
    patientId:               patientId,
    acute:                   acuteResults,
    mortality:               { probability: mortalityPred.probability, highRisk: isHighRisk(mortalityPred.probability) },
    mortalityOpenedByDoctor: mortalityOpenedByDoctor,
    familyMortalityVisible:  familyMortalityVisible,
    dnr:                     { probability: dnrPred.probability, highRisk: isHighRisk(dnrPred.probability) },
    dnrOpenedByDoctor:       dnrOpenedByDoctor,
    familyDnrVisible:        familyDnrVisible
  };
}

// ════════════════════════════════════════════════════════════════════
// HUMAN-IN-THE-LOOP: physician Approve / Reject / Edit of the LLM narratives
// ════════════════════════════════════════════════════════════════════
// Every clinician narrative (SHAP/LIME × 5 tasks) needs physician approval, rejection or editing,
// which builds an audit trail. For a task to be visible to the family, besides
// the staged safety gate (the manual switch of dod_30day / DNR), the task's
// LIME version must be approved or edited (the family view always uses LIME data);
// the SHAP review is only an audit record for the physician and does not affect family visibility.
function saveDoctorReview(patientId, task, xaiMethod, status, originalText, editedText, rejectReason) {
  if (!patientId) return { status: "error", message: "no patientId" };
  var props  = PropertiesService.getScriptProperties();
  var key    = "doctorReview_" + patientId + "_" + task + "_" + xaiMethod;
  var record = {
    status:       status,        // "approved" | "rejected" | "edited"
    originalText: originalText || "",
    editedText:   editedText    || "",
    rejectReason: rejectReason  || "",
    timestamp:    new Date().toISOString()
  };
  props.setProperty(key, JSON.stringify(record));
  return { status: "ok", record: record };
}

function getDoctorReview(patientId, task, xaiMethod) {
  if (!patientId) return null;
  var raw = PropertiesService.getScriptProperties().getProperty("doctorReview_" + patientId + "_" + task + "_" + xaiMethod);
  return raw ? JSON.parse(raw) : null;
}

// 2026-08-05: lets the physician clear the review record of a card in the UI
// (e.g. when the stored text became outdated after a system change), without asking an engineer to edit Script Properties
function resetDoctorReview(patientId, task, xaiMethod) {
  if (!patientId) return { status: "error", message: "no patientId" };
  PropertiesService.getScriptProperties().deleteProperty("doctorReview_" + patientId + "_" + task + "_" + xaiMethod);
  return { status: "ok" };
}

// 2026-09-09 (front-line deployment engineering: less click fatigue for physicians)
// Objective, non-sensitive tasks (ACUTE_TASKS: shock / ventilation / dialysis) can be approved in one batch instead of one by one;
// the sensitive tasks (dod_30day, DNR) deliberately have no batch version and keep mandatory one-by-one review.
// Only the LIME version is batch-approved, because family visibility depends on the LIME doctorReview state only (see the comment above saveDoctorReview);
// each task still calls runExplanation() once to produce the current text, stored as originalText; the full texts are returned
// so that the front end can show what was approved, rather than an opaque black-box approval.
function batchApproveObjectiveTasks(patientId, personalValues, education, doctorRole) {
  if (!patientId) return { status: "error", message: "no patientId" };
  var results = [];
  for (var i = 0; i < ACUTE_TASKS.length; i++) {
    var task = ACUTE_TASKS[i];
    try {
      var explanation = runExplanation(personalValues, education, doctorRole, "LIME", patientId, task);
      var record = {
        status:       "approved",
        originalText: explanation.doctor,
        editedText:   "",
        rejectReason: "",
        timestamp:    new Date().toISOString(),
        batchApproved: true
      };
      PropertiesService.getScriptProperties().setProperty(
        "doctorReview_" + patientId + "_" + task + "_LIME", JSON.stringify(record));
      results.push({ task: task, status: "approved", text: explanation.doctor });
    } catch (e) {
      results.push({ task: task, status: "error", message: e.message });
    }
  }
  return { status: "ok", results: results };
}

// Review of the family "integrated summary" (a layer separate from the single-task card review above:
// the family reads this summary, not the clinician card_doc narrative; the two
// differ, so they must be reviewed separately; approving the clinician version does not approve the family version)
function saveFamilySummaryReview(patientId, status, originalText, editedText, rejectReason) {
  if (!patientId) return { status: "error", message: "no patientId" };
  var props  = PropertiesService.getScriptProperties();
  var record = {
    status:       status,
    originalText: originalText || "",
    editedText:   editedText   || "",
    rejectReason: rejectReason || "",
    timestamp:    new Date().toISOString()
  };
  props.setProperty("familySummaryReview_" + patientId, JSON.stringify(record));
  return { status: "ok", record: record };
}

function getFamilySummaryReview(patientId) {
  if (!patientId) return null;
  var raw = PropertiesService.getScriptProperties().getProperty("familySummaryReview_" + patientId);
  return raw ? JSON.parse(raw) : null;
}

// 2026-08-05: lets the physician clear the review record of the family integrated summary in the UI
// (e.g. when the approved text became outdated after a system change); after clearing, the family view falls back
// to "pending review"; no clinical decision is lost, only the review state is reset
function resetFamilySummaryReview(patientId) {
  if (!patientId) return { status: "error", message: "no patientId" };
  PropertiesService.getScriptProperties().deleteProperty("familySummaryReview_" + patientId);
  return { status: "ok" };
}

// ════════════════════════════════════════════════════════════════════
// ERROR FLAG (cross-task conflict detection for one patient)
// ════════════════════════════════════════════════════════════════════
// Follows the idea of the researcher error-analysis page, but checks whether THIS patient's
// predictions across the 5 tasks contradict each other, not test-set statistics (the 5 test sets differ in size,
// 958-1758, and are not aligned by patient, so no data-set-level statistics here).
var ALL_TASKS = ["DNR", "dod_30day", "Vasopressor", "InvasiveVent", "dialysis"];

function checkErrorFlags(patientId) {
  if (!patientId) return { patientId: "", flags: [] };

  var flags = [];
  var taskData = {};
  ALL_TASKS.forEach(function(t) {
    var pred = getStoredPrediction(t, "LIME", patientId);
    var raw  = null;
    try { raw = getStoredTopFeaturesRaw(t, "LIME", patientId); } catch (e) { raw = null; }
    taskData[t] = { probability: pred.probability, raw: raw };
  });

  var acuteKnown  = ACUTE_TASKS.every(function(t) { return taskData[t].probability !== null; });
  var acuteAllLow = acuteKnown && ACUTE_TASKS.every(function(t) { return !isHighRisk(taskData[t].probability); });

  // Flag 1 — Acute-Mortality Mismatch
  if (acuteAllLow && isHighRisk(taskData["dod_30day"].probability)) {
    flags.push({
      type: "acute-mortality-mismatch",
      severity: "warning",
      message: "All three acute organ-dysfunction risks (shock/ventilation/dialysis) are low, but 30-day mortality is high risk. " +
                "This may indicate the model is picking up on mortality risk factors beyond organ dysfunction — further review is recommended."
    });
  }

  // Flag 2 — Organ-DNR Mismatch
  if (acuteAllLow && isHighRisk(taskData["DNR"].probability)) {
    flags.push({
      type: "organ-dnr-mismatch",
      severity: "warning",
      message: "All three acute organ-dysfunction risks are low, but the DNR probability is high. This may indicate the DNR task " +
                "has learned a signal unrelated to organ dysfunction (e.g., age, prior history) — reviewing plausibility is recommended."
    });
  }

  // Flag 3 — LIME top-5 outside the global SHAP top 30 (2026-11-17, 1111 meeting; replaces the 2026-11-10 rule that
  // compared LIME with the patient's own SHAP, so shapLocal_{pid}_{task} is no longer read). Flag a task when NONE of the
  // patient's LIME top-5 features is among the task's 30 most important global SHAP features (fixed per task, from
  // shap_dict.pkl; experiments/rebuild_8169/flag3_global_top30.py). 1,000-patient cohort: DNR 7.2%, 30-day mortality
  // 6.2%, the three acute tasks 0% (their LIME top-5 always holds a global top-3 feature); top 20 would flag 79% of DNR
  // (flag_rates_8169.py). Meaning: this patient's LIME explanation rests on features the model weighs little overall —
  // not that the explanation is wrong.
  var FLAG3_GLOBAL_SHAP_TOP30 = {"DNR": ["Age (day 3)", "Age (day 1)", "Age (day 2)", "Bilirubin (day 3)", "Bilirubin (day 2)", "Bilirubin (day 1)", "White cell count (day 3)", "Charlson comorbidity index (day 3)", "Platelet count (day 3)", "Albumin (day 3)", "White cell count (day 2)", "White cell count (day 1)", "SpO2 (day 3)", "Charlson comorbidity index (day 2)", "Platelet count (day 2)", "Albumin (day 1)", "Albumin (day 2)", "Platelet count (day 1)", "Charlson comorbidity index (day 1)", "GCS total (day 3)", "Norepinephrine dose (day 3)", "Potassium (day 3)", "GCS total (day 2)", "GCS total (day 1)", "Mean arterial pressure (day 3)", "PaO2/FiO2 ratio (day 3)", "Heart rate (day 3)", "Potassium (day 2)", "SpO2 (day 2)", "PaO2/FiO2 ratio (day 1)"], "dod_30day": ["Age (day 3)", "Bilirubin (day 3)", "Age (day 2)", "Age (day 1)", "GCS total (day 3)", "Bilirubin (day 2)", "Platelet count (day 3)", "White cell count (day 3)", "Albumin (day 3)", "Bilirubin (day 1)", "GCS total (day 2)", "GCS total (day 1)", "Platelet count (day 2)", "White cell count (day 2)", "Norepinephrine dose (day 3)", "Albumin (day 2)", "Platelet count (day 1)", "Urine output (day 3)", "Norepinephrine dose (day 1)", "White cell count (day 1)", "Norepinephrine dose (day 2)", "Mean arterial pressure (day 3)", "Albumin (day 1)", "BUN (day 3)", "PaO2/FiO2 ratio (day 3)", "PEEP (day 1)", "Lactate (day 3)", "Creatinine (day 3)", "Urine output (day 2)", "Respiratory rate (day 3)"], "Vasopressor": ["Norepinephrine dose (day 3)", "Lactate (day 3)", "Mean arterial pressure (day 3)", "Norepinephrine dose (day 2)", "Lactate (day 2)", "Heart rate (day 3)", "PaO2/FiO2 ratio (day 3)", "Mean arterial pressure (day 2)", "Potassium (day 3)", "Platelet count (day 3)", "SpO2 (day 3)", "Urine output (day 3)", "Bilirubin (day 3)", "Albumin (day 3)", "Norepinephrine dose (day 1)", "Heart rate (day 2)", "GCS total (day 3)", "BUN (day 3)", "PaO2/FiO2 ratio (day 2)", "Lactate (day 1)", "Potassium (day 2)", "Age (day 3)", "Albumin (day 2)", "Charlson comorbidity index (day 3)", "SpO2 (day 2)", "Platelet count (day 2)", "Charlson comorbidity index (day 2)", "Urine output (day 2)", "White cell count (day 1)", "BUN (day 2)"], "InvasiveVent": ["PEEP (day 3)", "PaO2/FiO2 ratio (day 3)", "SpO2 (day 3)", "Respiratory rate (day 3)", "PEEP (day 2)", "PaO2/FiO2 ratio (day 2)", "SpO2 (day 2)", "Respiratory rate (day 2)", "BUN (day 3)", "Creatinine (day 3)", "Norepinephrine dose (day 3)", "PEEP (day 1)", "Urine output (day 3)", "PaO2/FiO2 ratio (day 1)", "Bilirubin (day 3)", "Heart rate (day 3)", "Albumin (day 3)", "Respiratory rate (day 1)", "Potassium (day 3)", "SpO2 (day 1)", "BUN (day 2)", "Charlson comorbidity index (day 3)", "Creatinine (day 2)", "Age (day 3)", "Temperature (day 3)", "Norepinephrine dose (day 2)", "Bilirubin (day 1)", "White cell count (day 1)", "Platelet count (day 2)", "Platelet count (day 3)"], "dialysis": ["Creatinine (day 3)", "BUN (day 3)", "Urine output (day 3)", "Creatinine (day 2)", "BUN (day 2)", "Urine output (day 2)", "Potassium (day 3)", "Creatinine (day 1)", "SpO2 (day 3)", "BUN (day 1)", "Potassium (day 2)", "Urine output (day 1)", "PEEP (day 3)", "PaO2/FiO2 ratio (day 3)", "Albumin (day 3)", "Norepinephrine dose (day 3)", "Mean arterial pressure (day 3)", "White cell count (day 3)", "SpO2 (day 2)", "GCS total (day 3)", "PEEP (day 2)", "Age (day 3)", "GCS total (day 1)", "GCS total (day 2)", "Bilirubin (day 3)", "Age (day 2)", "Lactate (day 3)", "Potassium (day 1)", "Age (day 1)", "Albumin (day 2)"]};
  ALL_TASKS.forEach(function(t) {
    var limeRaw = taskData[t].raw;
    if (!limeRaw || !limeRaw.length) return;
    var top30 = FLAG3_GLOBAL_SHAP_TOP30[t];
    var top5 = limeRaw.slice(0, 5).map(function(f) { return f.feature; });
    if (!top5.some(function(f) { return top30.indexOf(f) >= 0; })) {
      flags.push({
        type: "shap-lime-conflict",
        task: t,
        severity: "info",
        message: taskLabel(t) + ": none of the top 5 LIME features for this patient is among the 30 features the model " +
                  "relies on most overall (global SHAP). The individual explanation may rest on features of little overall " +
                  "importance — interpret the listed features with caution."
      });
    }
  });

  // Flag 4 — High-Probability-Low-LIME-Certainty (2026-11-10: per-task cutoff). With the pooled concentration groups,
  // DNR / 30-day mortality / dialysis LIME is almost always "dispersed", so the old rule fired for nearly every
  // high-risk patient of those tasks. Now: high risk AND LIME entropy in the task's most dispersed 5% (95th percentile
  // of the 1,000-patient cohort, DNR/20261109_rebuild8169/xai/lime_runs.jsonl).
  var FLAG4_ENTROPY_CUT = {"DNR": 0.9917, "dod_30day": 0.9821, "Vasopressor": 0.9652, "InvasiveVent": 0.9652, "dialysis": 0.9903};
  ALL_TASKS.forEach(function(t) {
    var limeRaw = taskData[t].raw;
    if (!limeRaw || !isHighRisk(taskData[t].probability)) return;
    var uncertainty = buildLimeUncertaintySkill(limeRaw);
    if (uncertainty.entropy !== null && uncertainty.entropy >= FLAG4_ENTROPY_CUT[t]) {
      flags.push({
        type: "high-prob-low-certainty",
        task: t,
        severity: "warning",
        message: taskLabel(t) + ": the model's predicted probability is high, but the LIME explanation is very diffuse " +
                  "(several features have similar influence). This means the model is \"confident but can't point to a specific " +
                  "reason\" — extra attention is recommended."
      });
    }
  });

  return { patientId: patientId, flags: flags };
}

// Get (or create) the Drive folder
function getDriveFolder() {
  var folderName = "MedicalAI_XAI_Images";
  var folders = DriveApp.getFoldersByName(folderName);
  return folders.hasNext() ? folders.next() : DriveApp.createFolder(folderName);
}

// Save a JSON string to Google Drive and return the file ID (throws; the caller handles it)
function saveJsonToDrive(jsonStr, filename) {
  var folder   = getDriveFolder();
  var blob     = Utilities.newBlob(jsonStr, 'application/json', filename);
  var existing = folder.getFilesByName(filename);
  while (existing.hasNext()) { existing.next().setTrashed(true); }
  var file = folder.createFile(blob);
  file.setSharing(DriveApp.Access.ANYONE_WITH_LINK, DriveApp.Permission.VIEW);
  return file.getId();
}

// Save a base64 image to Google Drive and return the file ID (throws; the caller handles it)
function saveImageToDrive(base64Data, filename) {
  var folder   = getDriveFolder();
  var base64   = base64Data.replace(/^data:image\/\w+;base64,/, '');
  var blob     = Utilities.newBlob(Utilities.base64Decode(base64), 'image/png', filename);
  var existing = folder.getFilesByName(filename);
  while (existing.hasNext()) { existing.next().setTrashed(true); }
  var file = folder.createFile(blob);
  file.setSharing(DriveApp.Access.ANYONE_WITH_LINK, DriveApp.Permission.VIEW);
  return file.getId();
}

// One-off clean-up: deletes the old confusion-matrix / filter-analysis images left after the 2026-07-05 decision-tree / PDP change.
// Run it from the Apps Script editor (select the function, press Run); no deployment needed.
function cleanupOrphanedDriveImages() {
  var folder   = getDriveFolder();
  var tasks    = ["DNR", "dod_30day", "Vasopressor", "InvasiveVent", "dialysis"];
  var suffixes = ["full", "keep", "remove", "filter_remove", "filter_keep"];
  var deleted  = [];
  tasks.forEach(function(task) {
    suffixes.forEach(function(suffix) {
      var name  = "error_" + task + "_" + suffix + ".png";
      var files = folder.getFilesByName(name);
      while (files.hasNext()) {
        files.next().setTrashed(true);
        deleted.push(name);
      }
    });
  });
  Logger.log("Deleted " + deleted.length + " files: " + deleted.join(", "));
  return deleted;
}

function driveUrl(fileId) {
  return "https://drive.google.com/thumbnail?id=" + fileId + "&sz=w800";
}

function getStoredXAIImage(task, xaiMethod, patientId) {
  task      = task      || "DNR";
  xaiMethod = xaiMethod || "SHAP";
  var props  = PropertiesService.getScriptProperties();
  var prefix = (xaiMethod === "LIME" && patientId) ? (patientId + "_" + task) : task;
  var fileId = props.getProperty("xaiImageId_" + prefix + "_" + xaiMethod);
  if (fileId) return driveUrl(fileId);
  var img = props.getProperty("xaiImage_" + prefix + "_" + xaiMethod);
  if (img) return img;
  if (xaiMethod !== "SHAP" && patientId) {
    fileId = props.getProperty("xaiImageId_" + patientId + "_" + xaiMethod);
    if (fileId) return driveUrl(fileId);
    return props.getProperty("xaiImage_" + patientId + "_" + xaiMethod) || null;
  }
  return null;
}

function doGet() {
  return HtmlService.createHtmlOutputFromFile("index")
    .setTitle("Medical Risk Prediction Narrative Framework")
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}

function doPost(e) {
  try {
    var params = JSON.parse(e.postData.contents);

    if (params.action === "setTopFeatures" || params.action === "setPredictionResult") {
      var task = params.task || "DNR";
      var xaiMethod = params.xaiMethod || "SHAP";
      var props = PropertiesService.getScriptProperties();

      // Delete the old base64 / allTopFeatures first (frees Script Properties space), then write the new data
      props.deleteProperty("xaiImage_" + task + "_" + xaiMethod);
      props.deleteProperty("allTopFeatures_" + task + "_" + xaiMethod);

      props.setProperty("topFeatures_" + task + "_" + xaiMethod, JSON.stringify(params.topFeatures));
      if (xaiMethod === "SHAP") {
        props.setProperty("topFeatures_" + task, JSON.stringify(params.topFeatures));
      }
      if (params.allTopFeatures) {
        props.setProperty("allTopFeatures_" + task + "_" + xaiMethod, JSON.stringify(params.allTopFeatures));
      }
      var imgStatus = "no_image";
      if (params.imageData) {
        try {
          var imgId = saveImageToDrive(params.imageData, "xai_" + task + "_" + xaiMethod + ".png");
          props.setProperty("xaiImageId_" + task + "_" + xaiMethod, imgId);
          imgStatus = "drive:" + imgId.substring(0, 8);
        } catch(imgErr) {
          imgStatus = "err:" + imgErr.toString().replace(/[\r\n]/g, " ").substring(0, 60);
        }
      }
      if (params.prediction !== undefined) {
        props.setProperty("prediction_" + task + "_" + xaiMethod, String(params.prediction));
      }
      if (params.probability !== undefined) {
        props.setProperty("probability_" + task + "_" + xaiMethod, String(params.probability));
      }

      if (params.patientId) {
        var pid = params.patientId;
        var patientTaskKey = pid + "_" + task + "_" + xaiMethod;
        props.deleteProperty("xaiImage_" + patientTaskKey);
        props.deleteProperty("allTopFeatures_" + patientTaskKey);
        props.setProperty("topFeatures_" + patientTaskKey, JSON.stringify(params.topFeatures));
        if (params.allTopFeatures) {
          props.setProperty("allTopFeatures_" + patientTaskKey, JSON.stringify(params.allTopFeatures));
        }
        if (params.imageData) {
          try {
            var pidImgId = saveImageToDrive(params.imageData, "xai_" + pid + "_" + task + "_" + xaiMethod + ".png");
            props.setProperty("xaiImageId_" + patientTaskKey, pidImgId);
          } catch(e) { Logger.log("pid saveImage: " + e.toString()); }
        }
        if (params.prediction !== undefined) {
          props.setProperty("prediction_" + patientTaskKey, String(params.prediction));
        }
        if (params.probability !== undefined) {
          props.setProperty("probability_" + patientTaskKey, String(params.probability));
        }
        // 2026-11-08: this patient's own SHAP on the same 3-day window as LIME ({feature: value}),
        // per-patient SHAP; no longer read by checkErrorFlags since the 2026-11-17 Flag 3 redesign (kept for reference)
        if (params.localShap) {
          props.setProperty("shapLocal_" + pid + "_" + task, JSON.stringify(params.localShap));
        }
      }

      return ContentService
        .createTextOutput(JSON.stringify({
          status: "ok", task: task, xaiMethod: xaiMethod,
          count: params.topFeatures.length, img: imgStatus
        }))
        .setMimeType(ContentService.MimeType.JSON);
    }

    if (params.action === "setErrorAnalysis") {
      var task = params.task || "DNR";
      var props = PropertiesService.getScriptProperties();
      props.setProperty("errorAnalysis_" + task + "_meta", JSON.stringify({
        metrics:        params.metrics        || {},
        counts:         params.counts         || {},
        errorTreeRules: params.errorTreeRules || [],
        pdpCurves:      params.pdpCurves      || []
      }));
      if (params.errorTreeImage) {
        var tid = saveImageToDrive(params.errorTreeImage, "error_" + task + "_tree.png");
        props.setProperty("errorImgId_" + task + "_tree", tid);
        props.deleteProperty("errorImg_" + task + "_tree");
      }
      if (params.pdpImage) {
        var pdpId = saveImageToDrive(params.pdpImage, "error_" + task + "_pdp.png");
        props.setProperty("errorImgId_" + task + "_pdp", pdpId);
      }
      if (params.shapImage) {
        var sid = saveImageToDrive(params.shapImage, "error_" + task + "_shap.png");
        props.setProperty("errorImgId_" + task + "_shap", sid);
      }
      return ContentService
        .createTextOutput(JSON.stringify({ status: "ok", task: task }))
        .setMimeType(ContentService.MimeType.JSON);
    }

    if (params.action === "deleteKeys") {
      var props = PropertiesService.getScriptProperties();
      var deleted = [];
      if (params.keys) {
        params.keys.forEach(function(k) { props.deleteProperty(k); deleted.push(k); });
      } else if (params.prefix) {
        Object.keys(props.getProperties()).forEach(function(k) {
          if (k.startsWith(params.prefix)) { props.deleteProperty(k); deleted.push(k); }
        });
      }
      return ContentService
        .createTextOutput(JSON.stringify({ status: "ok", deleted: deleted, count: deleted.length }))
        .setMimeType(ContentService.MimeType.JSON);
    }

    if (params.action === "listKeys") {
      var props = PropertiesService.getScriptProperties();
      var allKeys = Object.keys(props.getProperties()).sort();
      return ContentService
        .createTextOutput(JSON.stringify({ keys: allKeys, count: allKeys.length }))
        .setMimeType(ContentService.MimeType.JSON);
    }

    if (params.action === "getProps") {
      var props = PropertiesService.getScriptProperties();
      var safeParse = function(v) {
        try { return JSON.parse(v); } catch (e) { return v; }
      };
      var result = {};
      if (params.keys) {
        params.keys.forEach(function(k) {
          var v = props.getProperty(k);
          result[k] = (v && v.startsWith("data:image")) ? "[image, " + v.length + " chars]" : (v ? safeParse(v) : null);
        });
      } else if (params.prefix) {
        Object.entries(props.getProperties()).forEach(function(entry) {
          var k = entry[0], v = entry[1];
          if (k.startsWith(params.prefix)) {
            result[k] = (v && v.startsWith("data:image")) ? "[image]" : safeParse(v);
          }
        });
      }
      return ContentService
        .createTextOutput(JSON.stringify(result))
        .setMimeType(ContentService.MimeType.JSON);
    }

    var personalValues = params.personalValues || "";
    var education  = params.education  || "0";
    var doctorRole = params.doctorRole || "doctor";
    var xaiMethod  = params.xaiMethod  || "SHAP";
    var task       = params.task       || "DNR";
    var result = runExplanation(personalValues, education, doctorRole, xaiMethod, params.patientId || "", task);

    return ContentService
      .createTextOutput(JSON.stringify(result))
      .setMimeType(ContentService.MimeType.JSON);

  } catch (err) {
    return ContentService
      .createTextOutput(JSON.stringify({ error: err.toString() }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}

// ════════════════════════════════════════════════════════════════════
// Data sufficiency gate
// ════════════════════════════════════════════════════════════════════
// Refuse: no model prediction / probability at all, or no feature-importance data -> no GPT call;
//           a fixed "insufficient data" message is returned, so the LLM never writes a narrative without data
// Cautious: features exist but are clearly few (less than half of the usual top 10) -> GPT is still called,
//           with an added instruction for a cautious tone, no firm conclusions, and a note that the evidence is limited
// Normal: enough features -> the normal flow
var DATA_SUFFICIENCY_MIN_FEATURES = 5;

function checkDataSufficiency(topFeaturesRaw, prediction, probability) {
  var hasPrediction  = prediction  !== null && prediction  !== undefined;
  var hasProbability = probability !== null && probability !== undefined && !isNaN(probability);
  var featureCount   = (topFeaturesRaw && topFeaturesRaw.length) ? topFeaturesRaw.length : 0;

  if (!hasPrediction || !hasProbability || featureCount === 0) {
    return { level: "insufficient", reason: "Missing model prediction, probability, or feature-importance data", featureCount: featureCount };
  }
  if (featureCount < DATA_SUFFICIENCY_MIN_FEATURES) {
    return { level: "partial", reason: "Feature-importance data is limited (only " + featureCount + " features)", featureCount: featureCount };
  }
  return { level: "sufficient", reason: "", featureCount: featureCount };
}

function buildDataSufficiencyRefusalText(role) {
  if (role === "family") {
    return "The analysis data for this patient is currently incomplete, so the system cannot provide a reliable narrative at this time. Please discuss the patient's condition directly with the care team.";
  }
  return "Data is currently insufficient (missing the model's prediction result or feature-importance data), so the system cannot produce a reliable narrative. Please confirm whether the model has completed a prediction for this patient/task, or check a different task.";
}

function buildDataSufficiencyHedgeInstruction() {
  return "\n\n[Data-volume note] The amount of feature-importance data currently available is limited, so the strength of the evidence is limited. " +
         "Use a conservative, cautious tone, and explicitly state that \"the following is only a preliminary inference based on currently limited feature data\". " +
         "Avoid giving definitive conclusions or absolute wording (such as \"definitely\" or \"absolutely\"), and recommend a full evaluation by the clinical team.";
}

// ════════════════════════════════════════════════════════════════════
// MAIN FUNCTIONS (skill composition layer)
// ════════════════════════════════════════════════════════════════════

function runExplanation(personalValues, education, doctorRole, xaiMethod, patientId, task) {
  xaiMethod  = xaiMethod  || "SHAP";
  doctorRole = doctorRole || "doctor";
  patientId  = patientId  || "";
  task       = task       || "DNR";

  // getStoredTopFeaturesRaw throws when there is no data at all (instead of returning an empty array);
  // it is caught here so that "nothing uploaded" also gets the gentle refusal of the data-sufficiency check,
  // instead of showing the raw exception to the user
  var topFeaturesRaw;
  try {
    topFeaturesRaw = getStoredTopFeaturesRaw(task, xaiMethod, patientId);
  } catch (e) {
    topFeaturesRaw = [];
  }
  var topFeatures    = formatFeatureList(topFeaturesRaw, xaiMethod);
  var predData       = getStoredPrediction(task, xaiMethod, patientId);
  var limeUncertainty = (xaiMethod === "LIME") ? buildLimeUncertaintySkill(topFeaturesRaw) : null;
  var dataSufficiency = checkDataSufficiency(topFeaturesRaw, predData.prediction, predData.probability);

  var props  = PropertiesService.getScriptProperties();
  var allRaw = (xaiMethod === "LIME" && patientId)
    ? (props.getProperty("allTopFeatures_" + patientId + "_" + task + "_" + xaiMethod) ||
       props.getProperty("allTopFeatures_" + patientId + "_" + xaiMethod))
    : props.getProperty("allTopFeatures_" + task + "_" + xaiMethod);
  var allTopStr = null;

  if (allRaw) {
    allTopStr = JSON.parse(allRaw).map(function(f) {
      var val = (f.shap_mean !== undefined) ? f.shap_mean : (f.value || 0);
      var sign = val >= 0 ? "+" : "";
      return f.rank + ". " + f.feature + " " + (f.direction || "") +
             "  (" + xaiMethod + ": " + sign + val.toFixed(4) + ")";
    }).join("\n");
  }

  var doctorText, familyText;
  if (dataSufficiency.level === "insufficient") {
    // Not enough data for a narrative: no GPT call, a fixed refusal is returned
    doctorText = buildDataSufficiencyRefusalText("doctor");
    familyText = buildDataSufficiencyRefusalText("family");
  } else {
    var doctorRoleInstruction = buildRoleInstruction(doctorRole, "", "0", task);
    var familyRoleInstruction = buildRoleInstruction("family", personalValues, education, task);
    if (dataSufficiency.level === "partial") {
      doctorRoleInstruction += buildDataSufficiencyHedgeInstruction();
      familyRoleInstruction += buildDataSufficiencyHedgeInstruction();
    }
    doctorText = callGPT(buildPrompt(
      topFeatures, xaiMethod, allTopStr, task,
      predData.prediction, predData.probability,
      doctorRoleInstruction,
      false, limeUncertainty
    ));
    familyText = callGPT(buildPrompt(
      topFeatures, xaiMethod, allTopStr, task,
      predData.prediction, predData.probability,
      familyRoleInstruction,
      true, limeUncertainty
    ));
  }

  var noHallucination = { flagged: false, matchedWords: [], mismatchType: null };

  return {
    topFeatures:      topFeatures,
    allTopFeatures:   allTopStr || "",
    xaiMethod:        xaiMethod,
    task:             task,
    taskLabel:        taskLabel(task),
    prediction:       predData.prediction,
    probability:      predData.probability,
    riskBand:         buildRiskBandLabel(predData.probability),
    limeUncertainty:  limeUncertainty,
    dataSufficiency:  dataSufficiency,
    doctor:           doctorText,
    family:           familyText,
    hallucinationFlag: {
      doctor: dataSufficiency.level === "insufficient" ? noHallucination : buildHallucinationCheckSkill(doctorText, predData.probability),
      family: dataSufficiency.level === "insufficient" ? noHallucination : buildHallucinationCheckSkill(familyText, predData.probability)
    },
    doctorReview: getDoctorReview(patientId, task, xaiMethod),
    xaiImage: getStoredXAIImage(task, xaiMethod, patientId)
  };
}

// generateDraft = true: write a new draft of the integrated summary (for physician preview / review; calls GPT)
// generateDraft = false (family view): no GPT call; only the reviewed final summary is returned
//   (approvedSummary), so that a family visit never generates a text nobody has reviewed
function runMultiTaskSummary(role, personalValues, education, patientId, xaiMethod, generateDraft) {
  role           = role           || "doctor";
  personalValues = personalValues || "";
  education      = education      || "0";
  patientId = patientId || "";
  xaiMethod = xaiMethod || "SHAP";

  // runMultiTaskSummary is currently called only for the family multi-task summary:
  // 1) whether dod_30day / DNR are shown is set by the physician's manual switch (staged safety gate, regardless of risk)
  // 2) for every task, the physician review of its LIME version must also be approved or edited (HITL) before it is shown;
  //    the SHAP review does not affect family visibility (the family view always uses patient-level LIME)
  // Tasks that do not qualify are removed from the returned tasks array (not rendered, rather than disabled).
  var gates = checkDisplayGates(patientId);

  var allTasks = [
    { id: "DNR",          label: "DNR (do-not-resuscitate)" },
    { id: "dod_30day",    label: "30-day mortality" },
    { id: "Vasopressor",  label: "Shock (vasopressor requirement)" },
    { id: "InvasiveVent", label: "Invasive ventilation requirement" },
    { id: "dialysis",     label: "Dialysis requirement" }
  ];

  var tasks = allTasks.filter(function(t) {
    var review = getDoctorReview(patientId, t.id, "LIME");
    var reviewed = review && (review.status === "approved" || review.status === "edited");
    if (!reviewed) return false;
    if (t.id === "DNR")       return gates.familyDnrVisible;
    if (t.id === "dod_30day") return gates.familyMortalityVisible;
    return true; // the three acute tasks only need the HITL review
  });

  var taskResults = tasks.map(function(t) {
    try {
      var pred = getStoredPrediction(t.id, xaiMethod, patientId);
      return {
        id:          t.id,
        label:       t.label,
        features:    getStoredTopFeatures(t.id, xaiMethod, patientId),
        prediction:  pred.prediction,
        probability: pred.probability,
        image:       getStoredXAIImage(t.id, xaiMethod, patientId)
      };
    } catch(e) {
      return { id: t.id, label: t.label, features: "(no data yet)", prediction: null, probability: null, image: null };
    }
  });

  // Exact probabilities are always hidden — only the risk band is shown (family-version privacy rule)
  var featContext = taskResults.map(function(t) {
    var predText = (t.probability !== null && t.probability !== undefined)
      ? "Model prediction: " + (t.prediction === 1 ? "high risk" : "low risk") +
        " (risk level: " + buildRiskBandLabel(t.probability) + ")\n"
      : "";
    return "[" + t.label + "]\n" + predText + t.features;
  }).join("\n\n");

  var draftSummary = "";
  var biasFlag = { flagged: false, matchedCategoryWords: [], matchedJustifyingWords: [] };
  if (generateDraft) {
    var prompt =
      "You are a clinical AI assistant. Below are the XAI analysis results (" + xaiMethod + " feature importance) currently open for display for this patient:\n\n" +
      featContext + "\n\n" +
      buildRoleInstruction(role, personalValues, education, null) + "\n\n" +
      "Based only on the prediction results provided above, generate a single integrated summary of 200 words or fewer in English. " +
      "Describe the patient's overall clinical risk status and the points worth attention, without mentioning or speculating about tasks that were not provided. " +
      "Return plain text only — no Markdown, no bullet points.";
    draftSummary = callGPT(prompt);
    // Only the family-facing draft is scanned — this is the text a family member will eventually read.
    biasFlag = buildBiasFlagSkill(draftSummary);
  }

  var summaryReview   = getFamilySummaryReview(patientId);
  var approvedSummary = null;
  if (summaryReview) {
    if (summaryReview.status === "approved") approvedSummary = summaryReview.originalText;
    else if (summaryReview.status === "edited") approvedSummary = summaryReview.editedText;
  }

  return {
    tasks:           taskResults,
    summary:         draftSummary,      // only filled when generateDraft=true, for physician preview
    biasFlag:        biasFlag,          // only meaningful when generateDraft=true: bias scan of draftSummary
    approvedSummary: approvedSummary,   // approved / edited final text; this is what the family view shows
    summaryReview:   summaryReview,     // current review state, shown in the clinician view
    gates:           gates
  };
}

function runErrorAnalysis(task) {
  task = task || "DNR";
  var props   = PropertiesService.getScriptProperties();
  var metaRaw = props.getProperty("errorAnalysis_" + task + "_meta");
  if (!metaRaw) throw new Error("No Error Analysis data has been received yet for " + taskLabel(task) + " — please run xai_error.py first.");

  var meta = JSON.parse(metaRaw);

  function imgUrl(suffix) {
    var id = props.getProperty("errorImgId_" + task + "_" + suffix);
    return id ? driveUrl(id) : (props.getProperty("errorImg_" + task + "_" + suffix) || null);
  }
  return {
    task:           task,
    taskLabel:      taskLabel(task),
    metrics:        meta.metrics        || {},
    counts:         meta.counts         || {},
    errorTreeRules: meta.errorTreeRules || [],
    pdpCurves:      meta.pdpCurves      || [],
    llmAnalysis:    callGPT(buildErrorAnalysisPrompt(task, meta.metrics, meta.counts, meta.errorTreeRules, meta.pdpCurves)),
    errorTreeImage: imgUrl("tree"),
    pdpImage:       imgUrl("pdp"),
    shapImage:      imgUrl("shap")
  };
}
