# The first version, before the team room

The agents worked one after another instead of talking. These results are kept as a comparison.

## Results so far (synthetic claims)

AI model: DeepSeek V4.1 Flash on Fireworks, low thinking. "Stopped" means asked about or sent to an investigator.

| Test | Fakes stopped | Honest people suspected |
|---|---|---|
| Practice, first live AI run | 6 of 6 | 3 of 14 |
| Practice, after adding the second check | 6 of 6 | 0 of 14 |
| First exam, AI, run once | 2 of 4 | 0 of 6 |
| Second exam, fixed rules only | 0 of 10 | 0 of 10 |
| Second exam, AI, run once | 10 of 10 | 0 of 10 |
| Simulated worlds before learning, no AI model | 62.7% | 2.0% |
| Simulated worlds after 5 rounds, no AI model | 96.0% | 3.5% |

What happened, in order:

1. The first live AI run suspected 3 honest patients because their bills were vague. It now has to name two facts, from
   two documents, that cannot both be true, and a second AI check looks for an ordinary explanation.
2. The first exam then missed 2 fakes. The saved conversations showed that the Detective had found both, but the second
   check dropped them. An explanation that is possible but not written in the records now leads to a question.
3. That code was frozen before the second exam's 20 claims were written. They use five kinds of trick not used before.
   All 10 fakes led to a question for the hospital. None was sent straight to an investigator.

4. The second exam was then repeated. Reading each claim once, the AI stopped 83 of 90 fakes over nine runs
   (`repeats.json`, `repeats_discussion.json`). One failed AI call was shown as fine, so the code now retries and then
   sends the claim to a person.
5. The Detective now reads again if its first read finds nothing. Over three runs, the final version stopped 29 of 30
   (`repeats_final.json`). These tricks were no longer new, so this shows steadiness, not skill with unseen fraud.
   No honest person was suspected or asked for anything in any of these runs.

Cost of the final version: about 3,800 tokens in and 4,100 out per claim, measured over 80 reviews. At Fireworks' listed
price for this model, that is a little under $4 for every 1,000 claims.

The simulated worlds are the average of 5 seeds (11 to 15), measured on claims never used for training.
