# Sales Performance Analyzer

Style: Modern Sales CRM
Source build flow: Upload sales files → revenue → targets → salesperson ranking → regional analysis → recommendations → Functional Chatbot

## Architecture role
Sales analytics architect; structure ingestion, revenue/target calculations, ranking, regional analysis and recommendation layer.

## Front-end design
Modern CRM-style light UI; revenue/target KPIs, leaderboard, regional/product charts, filters, insights, recommendations and data preview.

## Back-end design
Sales file ingestion; normalization; revenue/margin/target attainment calculations; salesperson/region aggregates; ranking logic; recommendation engine.

## Tech stack
HTML5, CSS3, JavaScript, SheetJS, Chart.js; optional Python/Pandas + Streamlit.

## Skills
Sales KPI design; target attainment; segmentation; ranking; regional analysis; trend analysis; business recommendation writing.

## Subagents
Sales Data Profiler; KPI Agent; Ranking Agent; Regional Analyst; Recommendation Agent; QA Agent.

## Hooks
Pre-upload validation; currency/date normalization; duplicate-order check; post-aggregation reconciliation; ranking tie check; recommendation evidence hook.

## Guardrails
No unsupported causal claims; protect customer/salesperson data; minimum sample thresholds for rankings; disclose missing data; recommendations tied to observed metrics.

## Governance
Role-based access; customer-data minimization; audit trail; retention; transparent KPI definitions; fairness in salesperson comparisons; DPDP-aligned personal-data handling.

## Test set
500-row synthetic sales dataset across salesperson, region, product, channel, target, revenue, margin and dates; edge cases for returns, duplicates and missing targets.

## Evaluation
Revenue reconciliation; target-attainment accuracy; ranking correctness; regional aggregation accuracy; chart/filter consistency; recommendation relevance; performance.
