# Hard requests: design

**Why.** On the 13 easy requests of `golden.yaml` Aegis and `qwen3.5:9b` alone both score 13 of 13. So nobody knows whether a second local model helps, and what it costs when the assessor rates a request too low (11 of 42). Approved by Dmitry on 2026-12-31: documents and code, difficulty measured instead of guessed.

**Goal.** `aegis eval --hard` answers two questions:

1. On which requests is the small model wrong and the large one right?
2. Does the router send exactly those to the large model?

**Not a goal.** Writing code, real documents of Athena, cloud models, thinking mode, the console UI.

## Approaches

1. Collect hard prompts by hand. Rejected: the difficulty is a guess, and answers need a judge.
2. Let the model write code and run it. Later: it needs an isolated place to run foreign code.
3. **Tasks made by code from random data (chosen).** The answer is computed, a seed repeats the set, nothing of the model is executed.

## Tasks

Six families, ten questions each, 60 in all. Sizes 1 to 3 in turn. English, German and Russian in turn.

| Family | Kind | Task | What grows with the size |
|---|---|---|---|
| editions | document | which fee was in effect on a day, when every edition replaces only what it names | editions, classes, order |
| tariff | document | total price under rules for long stays, clubs, late booking and cleaning | rules that apply |
| lookup | document | follow head of department and stand-in from person to person to a room | steps, people |
| loop | code | what does a loop with state print | length of the list |
| alias | code | what do two lists hold when one may be the other | operations |
| recursion | code | what does a recursive function with a shared default argument return | depth |

Steps are allowed, the last line holds the answer alone. Graded by code like the logic suite.

## Proof of the test

- Documents: a second solver in the tests reads the finished text and must agree.
- Code: the tests run the program from the prompt and compare what it prints. Only our own programs are run.

## Run

Every active local model answers all questions, temperature 0, thinking off, one model after the other, so that nothing is reloaded. Then the real pipeline routes every prompt as confidential, which leaves local models only. The answer of the chosen model is already known, so the router costs no further answers.

A stopped run continues, as in `aegis test`.

## Result

- Right answers per family, smallest and largest model.
- Both right, only the large one, only the small one, none.
- Strategies: always small, always large, Aegis, best possible choice. Each with its range, and Aegis against always large on the same questions.
- Requests that needed the large model, and how many of them were sent there.
