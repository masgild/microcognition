export const CONVERSATION_ENDED_MESSAGE =
  "This conversation is over because Micro is unequipped and doesn't discuss this type of subject.";

const HARMFUL_PATTERNS = [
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

