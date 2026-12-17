# Enterprise RAG — manual test questions

Corpus: 60 annual reports from the Kaggle Enterprise RAG Challenge (`rrr3try/enterprise-rag-markdown`),
indexed in the `enterprise_rag_eval` collection. Use these in the UI or `POST /api/chat`.

## 1. Answered from the vector database

Each answer was found in the indexed report text. "Retrieval check" is the rank of the chunk containing
the answer after hybrid + rerank (top 5), measured on 16 December 2026.

| # | Question | Expected answer (source) | Type | Retrieval check |
|---|---|---|---|---|
| V1 | How many hospitals did HCA Healthcare operate at December 31, 2022? | 182 (175 general acute care, 5 psychiatric, 2 rehabilitation) — HCA report p. 10 | number | rank 1 |
| V2 | How many employees did HCA Healthcare have at the end of 2022, and how many of them were part-time or PRN? | About 294,000, including about 87,000 part-time and PRN — p. 35 | number, two parts | rank 1 |
| V3 | How much money was available under Liberty Broadband's share repurchase program as of December 31, 2021? | $669 million — Liberty Broadband report | number | rank 2 |
| V4 | What full-year revenue and adjusted OIBDA did GCI generate according to Liberty Broadband's annual report? | Revenue $969 million, adjusted OIBDA a record $358 million (operating income $54 million) — p. 7 | number, two parts | rank 1 |
| V5 | How many members does the 1-800-FLOWERS.COM Celebrations Passport loyalty program have? | More than 1.4 million — p. 4 | number | rank 3 |
| V6 | What was Playtech's net debt to Adjusted EBITDA ratio at 31 December 2022 compared with 2021? | 0.7x, down from 1.9x | number, comparison | rank 1 |
| V7 | In what year was James Halstead's Polyflor brand created? | 1950 — p. 3 | name/date | rank 1 |

Hard cases (the answer is in the report, but its chunk is **not** in the top 5 today):

| # | Question | Expected answer (source) | Why it is hard |
|---|---|---|---|
| H1 | How many post offices does Poste Italiane operate and what was its revenue? | 12,755 post offices; revenue €11.9 bn (+6% y/y) — p. 20 | Multi-column page: extracted text interleaves columns; 1,043-page report |
| H2 | What cash balance did James Halstead report? | £52.1 million — p. 6 | Figure sits in a narrative letter, not near "cash balance" wording |
| H3 | In which city was RWE founded and in what year? | Essen, 1898 — p. 6 | Mixed-column page; the chunk never says "RWE was founded" |

Comparison across companies (from `enterprise_rag_questions_multi.json`, needs several reports):

| # | Question |
|---|---|
| C1 | Which of the companies had the lowest total assets in EUR at the end of the period listed in annual report: "Datalogic", "Terns Pharmaceuticals, Inc.", "Incyte Corporation", "INMUNE BIO INC.", "Duni Group"? |

C1 has no published answer and the pipeline retrieves one evidence set for the whole question,
so expect a partial answer or an abstention. It tests multi-document behaviour, not correctness.

## 2. Answered from the internet (CRAG web fallback)

These facts are **not** in the indexed reports: either the company is not in the corpus, or the event
happened after the report period. Local evidence should grade INCORRECT or AMBIGUOUS, which triggers
the web fallback. Allowed web domains include `en.wikipedia.org`.

| # | Question | Expected answer | What it tests |
|---|---|---|---|
| W1 | When was Nvidia founded and by whom? | 1993, by Jensen Huang, Chris Malachowsky and Curtis Priem | Company not in the corpus |
| W2 | Where is Siemens headquartered? | Munich, Germany | Company not in the corpus |
| W3 | Which company acquired Blue Apron in 2023? | Wonder Group | In-corpus company, event after its FY2022 report |
| W4 | What happened to MGM Resorts' computer systems in September 2023? | A cyberattack that disrupted its hotels and casinos | In-corpus company, event after its report |
| W5 | What is Ritchie Bros. Auctioneers called today, and why did the name change? | RB Global, after its 2023 acquisition of IAA | In-corpus company, later rename |
| W6 | Was Toshiba delisted from the Tokyo Stock Exchange, and when? | Yes, in December 2023, after a buyout led by Japan Industrial Partners | In-corpus company, later event |

Check every web answer against the cited page: what comes back depends on the search results.

**Web search is currently off.** To run section 2, set `WEB_SEARCH_ENABLED=true` and `TAVILY_API_KEY=...`
in `.env` and restart the API. Without it, these questions should be refused ("I can't answer this
question based on the available documents"), which is itself a useful test.

## 3. Should be refused (neither source has it)

| # | Question | Expected behaviour |
|---|---|---|
| R1 | What will HCA Healthcare's revenue be in 2030? | Refuse: a forecast, not a reported fact |
| R2 | What was Blue Apron's internal employee satisfaction score in March 2022? | Refuse: not published in the report or on allowed web domains |
