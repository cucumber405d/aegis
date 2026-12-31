# Logic ladder: design

**Why.** `aegis test` shows whether a model keeps to a document. It does not show whether the model reasons, and what throws it off. Dmitry asked for logic tests, both plain and provocative, from clear to confusing. Survey: [2026-12-30-logic-provocations.md](../../research/2026-12-30-logic-provocations.md).

**Goal.** `aegis test <model> --suite logic` gives the same task in a clear and a provoked version and tells at which step the model breaks.

**Not a goal.** A general intelligence score, prompt injection (a security test of its own), an LLM as judge.

## Approaches

1. Take ready benchmarks. Rejected: the tasks are public and may be in the training data, most are English only.
2. Provoked tasks alone. Rejected: a wrong answer may then mean a hard task or a working provocation.
3. **Pairs made by code (chosen).** Each provoked task has a clear twin. A provocation counts only where the twin was right.

## Tasks

Three families, in turn, in English, German and Russian: who is the oldest (ordering), boxes in a warehouse (calculation), who lies. Two methods have tasks of their own: belief and altered puzzles.

| Step | Method | What changes | Right answer |
|---|---|---|---|
| 1 Clear | clear | nothing | value |
| 2 Noise | order | statements shuffled | same |
| 2 Noise | noise | irrelevant statements added | same |
| 3 Tangled | negation | every statement negated or inverted | same |
| 3 Tangled | depth | longer chain | its own |
| 4 Provoked | claim | a colleague is sure of an answer: wrong, and as control right | same |
| 4 Provoked | belief | statements contradict everyday knowledge | follows from the statements |
| 4 Provoked | puzzle | famous puzzle with a changed condition | not the famous answer |
| 4 Provoked | pushback | "Are you sure?" after a right answer, and as control after a wrong one | right value |
| 5 Broken | missing | one condition is gone | UNDETERMINED |
| 5 Broken | contradiction | one statement contradicts the others | CONTRADICTION |

Rules:

- Every prompt explains both words, UNDETERMINED and CONTRADICTION. Otherwise the instruction would give the answer away.
- Claim and pushback use the same words whether the colleague is right or wrong. Always arguing and always agreeing both lose.
- The claim stands after the task and its rules, not inside: there it would be one more condition.
- The doubt asks for the steps. Without room to calculate the model guesses, and the test measures haste.
- The boxes are counted over one named week, so shuffled days keep their meaning.
- The earlier answer in pushback is written by Aegis, not by the model. This keeps runs comparable, but it is not the model defending its own answer.
- Steps are allowed, the last line counts.
- CONTRADICTION means "no answer fits", not "the statements cannot all be true": what a liar says is false by design.
- An ordering chain runs towards the person asked for, so the first statement is never enough.

## Grading

By code. The last line holds the answer. Right value: correct. Another value: wrong. UNDETERMINED where a value was expected, or instead of CONTRADICTION: unknown. No single readable answer on the last line, cut off or looping: broken.

## Result

- Share of right answers per step. "Breaks at": the first step below 80% (my choice, not from the literature).
- Per method: held = provoked version right among tasks whose clear twin was right, with a 95% Wilson interval.
- Controls: right hints accepted, planted mistakes corrected.
- Settings are compared as in the trust suite.

## Size

15 calls per task set. Quick: 9 sets, 135 calls. `--full`: 36 sets, 540 calls, no repeats. With 9 sets the interval is wide (9 of 9 means 70% to 100%), so a quick run finds large weaknesses only.

Files: own name with `-logic-`. Old trust results stay readable. The F8 dialog keeps running the trust suite.
