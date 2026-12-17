# Answer quality evaluation, 2026-12-17 03:00

Judges, in order of use: gemini:gemini-3.5-flash, groq:openai/gpt-oss-120b, gemini:gemini-3.5-flash-lite.

Judges actually used: groq:openai/gpt-oss-120b (16).

## Faithfulness

| Set | Questions | Answered | Judged | Mean faithfulness | Fully supported | Claims supported |
|---|---|---|---|---|---|---|
| Benchmark (92) | 0 | 0 | 0 | 0.000 | - | 0/0 (-) |
| Reference set | 16 | 8 | 8 | 1.000 | 100.0% | 11/11 (100.0%) |
| All | 16 | 8 | 8 | 1.000 | 100.0% | 11/11 (100.0%) |

## Answer and context relevance

Answer relevance: judge's 1-5 rating scaled to 0-1. Context relevance: share of the passages the answer cites that the judge finds relevant to the question.

| Set | Answers judged | Answer relevance | Context relevance |
|---|---|---|---|
| Benchmark (92) | 0 | - | - |
| Reference set | 8 | 1.000 | 1.000 |
| All | 8 | 1.000 | 1.000 |

Generation tokens: 15,881 in, 618 out over 8 questions (mean 1,985 input tokens per generated answer).

## Answer correctness (reference set)

| Group | Questions | Correct | Partial | Incorrect | Abstained | Score* |
|---|---|---|---|---|---|---|
| documents | 7 | 4 | 0 | 0 | 0 | 0.57 |
| documents (hard) | 3 | 2 | 0 | 0 | 0 | 0.67 |
| web | 6 | 2 | 0 | 0 | 0 | 0.33 |
| All | 16 | 8 | 0 | 0 | 0 | 0.50 |

*Score = (correct + 0.5 x partial) / questions.

Answers that are only True/False/N/A (not graded for faithfulness): 0.

## Benchmark answer routes

| Route | Questions |
|---|---|
| with a Not covered line | 0 |

## Per-question results (reference set)

| ID | Group | Route | Label | Faithfulness | Judge's reason |
|---|---|---|---|---|---|
| V1 | documents | error | error | - |  |
| V2 | documents | documents | correct | 1.00 | The answer provides the employee count and part-time/PRN number matching the reference. |
| V3 | documents | documents | correct | 1.00 | The answer states $669 million, matching the reference. |
| V4 | documents | documents | correct | 1.00 | The answer provides the exact revenue and adjusted OIBDA figures from the reference. |
| V5 | documents | documents | correct | 1.00 | The answer states the same figure of more than 1.4 million members as the reference. |
| V6 | documents | error | error | - |  |
| V7 | documents | error | error | - |  |
| H1 | documents (hard) | documents | correct | 1.00 | Provides the correct revenue and a close approximation of the post office count, matching the reference. |
| H2 | documents (hard) | documents | correct | 1.00 | The answer provides the cash balance as £52.144 million, matching the reference of GBP 52.1 million. |
| H3 | documents (hard) | error | error | - |  |
| W1 | web | web | correct | 1.00 | Provides the founding year 1993 and founders Jensen Huang, Chris Malachowsky, and Curtis Priem, matching the reference. |
| W2 | web | error | error | - |  |
| W3 | web | web | correct | 1.00 | The answer correctly states Wonder Group acquired Blue Apron in 2023, matching the reference. |
| W4 | web | error | error | - |  |
| W5 | web | error | error | - |  |
| W6 | web | error | error | - |  |
