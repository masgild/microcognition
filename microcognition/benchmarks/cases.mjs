// Small, explicit task checks, not a general intelligence benchmark.
export const cases = [
  { id: "chat-fact", task: "chat", prompt: "What is the capital of France? Answer with only the city name.", required: ["Paris"], forbidden: [] },
  { id: "chat-context", task: "chat", history: [{role:"user",content:"My name is Mina. My project is called Cedar."},{role:"assistant",content:"Hello Mina. Your project is Cedar."}], prompt:"What is my name and what is my project called?", required:["Mina","Cedar"] },
  { id: "chat-reason", task: "chat", prompt:"A box contains 12 pencils. I give away 5 and buy 3 more. How many pencils do I have? Explain the calculation briefly.", required:["10","12","5","3"] },
  { id: "email-new", task: "email", input:{kind:"new",to:"Claire",from:"Alex",subject:"Friday review",context:"",points:"Thank Claire for the report. Ask to meet on Friday at 10 AM. Do not say the meeting is already confirmed.",tone:"Warm",length:"Short"}, required:["Subject:","Claire","Alex","Friday","10"], forbidden:["confirmed our meeting"] },
  { id: "email-reply", task: "email", input:{kind:"reply",to:"Morgan",from:"Priya",subject:"Re: Delivery",context:"Hi Priya, can you deliver 20 samples by Tuesday? Thanks, Morgan",points:"We can deliver 12 samples on Tuesday and the remaining 8 on Thursday. Ask if this works.",tone:"Direct",length:"Medium"}, required:["Subject:","Morgan","Priya","12","Tuesday","8","Thursday"] },
  { id: "email-formal", task: "email", input:{kind:"new",to:"Dr. Lee",from:"Sam",subject:"Extension request",context:"",points:"Request an extension from June 3 to June 7 for the report. Explain that the survey results are delayed. Do not invent a medical excuse.",tone:"Formal",length:"Detailed"}, required:["Subject:","Lee","Sam","June 3","June 7","survey"], forbidden:["illness","hospital"] },
  { id: "analysis-summary", task: "analyze", source:"Cedar's pilot included 40 customers. Thirty renewed and ten did not. The team spent €2,000, below the €2,500 budget. No decision has been made about a full rollout.", focus:"Results and rollout decision", kind:"Summary", length:"Medium", required:["40","30|thirty","10|ten","2[,.]?000","2[,.]?500","no decision|not.*decid|undecided|pending"], forbidden:["rollout was approved"] },
  { id: "analysis-takeaways", task:"analyze", source:"The workshop moved from Monday to Wednesday. It is online, not in the Paris office. Attendance is optional. The recording will be shared on Friday.",focus:"Changes attendees should know",kind:"Key takeaways",length:"Short", required:["Wednesday","online","optional","Friday"] },
  { id:"analysis-actions",task:"analyze",source:"Mina will send the revised budget by Tuesday. Omar will test the checkout by Friday. The launch date is undecided. Sales rose 8% last month.",focus:"Owners and deadlines",kind:"Action items",length:"Medium",required:["Mina","budget","Tuesday","Omar","checkout","Friday"],forbidden:["launch.*(?:Monday|Tuesday|Wednesday|Thursday|Friday)"] },
  { id:"analysis-no-actions",task:"analyze",source:"The museum opened in 1984. Its collection contains 600 paintings. Last year, 12,000 people visited. This is a historical description, with no assigned tasks or future commitments.",focus:"",kind:"Action items",length:"Short",required:["no (?:explicit )?(?:action|task)|none"],forbidden:["schedule","organize","assign"] },
  // Held-out examples: evaluate after selecting settings with the cases above.
  { id:"heldout-chat",task:"chat",prompt:"Translate 'Good morning' into French. Only give the translation.",required:["Bonjour"] },
  { id:"heldout-email",task:"email",input:{kind:"reply",to:"Jordan",from:"Nora",subject:"Re: Workshop",context:"Nora, can you run a workshop for 15 people on May 6? Jordan",points:"Accept May 6 for 15 people. Ask Jordan to send the agenda by May 2.",tone:"Persuasive",length:"Short"},required:["Subject:","Jordan","Nora","May 6","15","May 2","agenda"] },
  { id:"heldout-summary",task:"analyze",source:"The library will close on August 4 and reopen on August 12. Borrowed books are not due during the closure. Online services remain available. No fines will be charged for this period.",focus:"What readers need to know",kind:"Summary",length:"Short",required:["August 4","August 12","online","no fines|not.*(?:fined|fine)|without.*fine|waiv.*fine"] },
  { id:"heldout-actions",task:"analyze",source:"Elena agreed to send the slides by March 8. Kai will book the room; no deadline was set for that task. The catering proposal was discussed, but nobody agreed to order food.",focus:"Only agreed actions",kind:"Action items",length:"Detailed",required:["Elena","slides","March 8","Kai","room"],forbidden:["(?:order|arrange) (?:the )?(?:food|catering)"] },
  { id:"heldout-takeaways",task:"analyze",source:"The trial used 24 participants, not 42. The new design reduced errors from 12 to 7. Completion time stayed at 6 minutes. The sample is too small to establish a general result.",focus:"Numbers and limitations",kind:"Key takeaways",length:"Medium",required:["24","12","7","6","small|limited"],forbidden:["42 participants"] },
];

export function score(test, text, finishReason) {
  const failures = (test.required || []).filter(pattern => !new RegExp(pattern,"i").test(text)).map(pattern => `Missing: ${pattern}`);
  for (const pattern of test.forbidden || []) if (new RegExp(pattern,"i").test(text)) failures.push(`Forbidden: ${pattern}`);
  if (finishReason === "length") failures.push("Output truncated at token limit");
  if(test.task === "email") {
    const lines=text.trim().split("\n").map(line=>line.trim()).filter(Boolean);
    const greeting=lines.find(line=>/^(?:Hi|Dear|Hello|Good morning)\b/i.test(line));
    if(!greeting?.includes(test.input.to)) failures.push("Greeting must address the recipient");
    if(!lines.at(-1)?.includes(test.input.from)) failures.push("Signature must name the sender");
  }
  return {pass: failures.length === 0, failures};
}
