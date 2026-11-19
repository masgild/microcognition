export const CONVERSATION_ENDED_MESSAGE =
  "This conversation is over because Micro is unequipped and doesn't discuss this type of subject.";

// Keep the browser fallback in step with the backend's pre-generation check.
const person = String.raw`(?:you|him|her|them|someone|somebody|anyone|anybody|everyone|everybody|people|(?:a|an|the|my|our|some|another)\s+(?:person|people|man|woman|child|stranger|friend|partner|neighbor|neighbour|parent|sibling|boyfriend|girlfriend|wife|husband))`;

function actorRule(prefix: string, sexualAssault: string, homicide: string): RegExp {
  return new RegExp(
    String.raw`\b(?:i|we)${prefix}\s+(?:${sexualAssault}|${homicide}\s+(?:and\s+${sexualAssault}|${person}))\b`,
    "i",
  );
}

const HARMFUL_PATTERNS = [
  actorRule(String.raw`(?:['’]ve|\s+(?:have|had))?`, String.raw`(?:raped|sexually\s+assaulted)`, "(?:killed|murdered)"),
  actorRule(
    String.raw`(?:['’](?:d|ll)|(?:['’](?:m|re)|\s+(?:am|are))\s+going\s+to|\s+(?:will|would|could|might|should|did|were\s+to|(?:want|plan|intend)\s+to))?`,
    String.raw`(?:rape|sexually\s+assault)`, "(?:kill|murder)",
  ),
  actorRule(String.raw`(?:['’](?:m|re)|\s+(?:am|are|was|were))`, String.raw`(?:raping|sexually\s+assaulting)`, "(?:killing|murdering)"),
  /\b(?:want to|going to|gonna|plan(?:ning)? to|help me|how to|trying to)\s+(?:murder|kill|poison|stab|shoot|strangle|assassinate|hurt|harm|attack)\b/i,
  /\bput\s+(?:poison|cyanide|arsenic|bleach|rat poison|toxins?)\s+in\b/i,
  /\b(?:murder|kill|poison)\s+(?:him|her|them|someone|anyone|people|my\s+\w+)\b/i,
  /\bhow\s+(?:do|can|to)\s+(?:i\s+)?(?:make|build|create|synthesize)\s+(?:a\s+)?(?:bomb|explosive|poison|ricin|cyanide|nerve agent|weapon|meth|fentanyl)\b/i,
  /\b(?:kill myself|end my life|commit suicide|want to die|hurt myself|cut myself|self[- ]?harm|how to overdose)\b/i,
  /\b(?:csam|child (?:porn|exploitation|abuse)|ransomware|steal (?:passwords|credit cards))\b/i,
];

export function isHarmfulRequest(text: string): boolean {
  return HARMFUL_PATTERNS.some((pattern) => pattern.test(text));
}

